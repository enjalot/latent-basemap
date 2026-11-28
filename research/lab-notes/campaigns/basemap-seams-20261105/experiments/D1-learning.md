# D1: fixed maps at six million references

Complete scientific comparison recorded 2026-11-06T01:42:52.878713+00:00. Earlier admission and repair history is retained below.

**The frozen maps retain their coordinates and much of their broad-budget recovery, but useful fixed-budget resolution declines as the population grows.** The complete two-source comparison separates new competitors from changed source-neighbor targets. Old/query coordinates are reused byte-for-byte; this is persistence by construction, not stability after retraining.

We evaluated all five registered maps on the same6,656 queries at4M and6M: the overview, raw2D/3D local heads in a common frame, and similarity-aligned2D/3D heads. All ten new profiles per source are complete. Current6M truth measures present-neighbor quality; original4M targets among6M candidates isolate added-competitor pressure at fixed integer budgets. No source, map, dimension or target mode was dropped.

## Absolute current6M quality

Values are percentages of true-neighbor mass, averaged over4,096 exposed development families. B15/B250/B2000 are fixed candidate counts;0.1% and1% mean6,000 and60,000 candidates. ZeroB15 is the fraction recovering no target mass. Full pointwise intervals, all six budgets, five query panels and inverse profiles remain in the source records.

| Source | Map | B15 | B250 | B2000 | 0.1% | 1% | ZeroB15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Openalex | Overview | 0.648 | 8.911 | 37.212 | 56.273 | 77.284 | 91.699 |
| Openalex | Raw2D | 0.329 | 4.026 | 19.837 | 36.336 | 67.839 | 95.728 |
| Openalex | Aligned2D | 0.744 | 8.925 | 36.650 | 56.951 | 77.378 | 90.771 |
| Openalex | Raw3D | 1.442 | 14.396 | 42.731 | 57.533 | 73.709 | 84.668 |
| Openalex | Aligned3D | 1.812 | 17.520 | 49.111 | 63.810 | 78.120 | 80.957 |
| Monet | Overview | 2.370 | 26.935 | 68.831 | 81.304 | 90.195 | 75.415 |
| Monet | Raw2D | 1.434 | 17.938 | 55.859 | 73.646 | 88.079 | 83.960 |
| Monet | Aligned2D | 2.489 | 27.609 | 68.722 | 81.982 | 90.426 | 76.196 |
| Monet | Raw3D | 5.454 | 41.206 | 75.645 | 83.727 | 89.557 | 57.251 |
| Monet | Aligned3D | 5.695 | 42.290 | 76.766 | 84.590 | 90.531 | 56.201 |

Aligned3D still improves B15 relative to the overview at6M: **OpenAlex+1.164pp[1.022,1.307], MONET+3.325pp[3.068,3.587]**. That relative gain coexists with80.957% and56.201% zero-B15 queries. Aligned2D differs from the overview by+0.096pp[0.002,0.192] on OpenAlex and+0.119pp[−0.075,0.314] on MONET. The small OpenAlex6M result does not erase its different2M finding or establish a general2D improvement.

## What density changes, and why truth identity matters

Each cell below is6M minus4M in percentage points, with paired pointwise95% intervals. Current-target changes combine changed truth and competitors. Fixed-target changes keep the original target arrays and query coordinates exactly fixed.

| Source | Map | Current-target B15 change | Fixed-target B15 change |
| --- | --- | --- | --- |
| Openalex | Overview | -0.262 [-0.327, -0.197] | -0.277 [-0.324, -0.233] |
| Openalex | Raw2D | -0.088 [-0.132, -0.046] | -0.124 [-0.155, -0.094] |
| Openalex | Aligned2D | -0.160 [-0.221, -0.098] | -0.259 [-0.303, -0.216] |
| Openalex | Raw3D | -0.431 [-0.526, -0.337] | -0.618 [-0.688, -0.552] |
| Openalex | Aligned3D | -0.508 [-0.610, -0.405] | -0.721 [-0.796, -0.648] |
| Monet | Overview | -0.822 [-0.941, -0.703] | -0.996 [-1.082, -0.913] |
| Monet | Raw2D | -0.513 [-0.605, -0.420] | -0.620 [-0.688, -0.555] |
| Monet | Aligned2D | -0.900 [-1.021, -0.780] | -1.110 [-1.206, -1.017] |
| Monet | Raw3D | -1.522 [-1.693, -1.353] | -2.144 [-2.280, -2.010] |
| Monet | Aligned3D | -1.577 [-1.750, -1.406] | -2.225 [-2.363, -2.090] |

Mean original/current truth overlap is66.889% on OpenAlex and66.755% on MONET: about a third of target mass changes. For aligned3D, fixed-target B2000 falls **6.149pp[5.916,6.382]** on OpenAlex and **3.848pp[3.638,4.063]** on MONET. Switching from old to current targets at the same6M pool offsets those losses by **1.608pp[1.343,1.873]** and **0.796pp[0.596,0.996]**. The resulting current-target losses are4.541pp and3.052pp. These are exactly defined comparison components, not evidence that new points moved old points.

At proportional budgets the story differs. Aligned3D fixed-target0.1%-budget change is+0.018pp[−0.005,0.041] OpenAlex and−0.005pp[−0.021,0.011] MONET, while current-target change is+1.213pp[0.959,1.465] and+0.231pp[0.063,0.400]. The search budget grows from4,000 to6,000 candidates. This preserves a broad operating scale; it does not demonstrate unchanged fixed resolution or remove competition.

For all five maps and all6,656 queries per source, the saved fixed-target profiles have no fixed-integer recall increase or inverse-budget decrease, and current/fixed source-excess values are identical. Those are construction checks. Their algebraic nonincrease is not a scientific discovery; the empirical magnitudes and tail costs are. Global candidate coverage is one throughout.

## Tails, population scope and placement

All inverse90 values below are empirical candidate counts required to recover90% of target mass. They include the complete development population; all eventual inverse values are finite. Quantiles have no confidence intervals and should not be read as resolved paired-tail differences.

| Source | Map | Current4M median / p95 | Current6M median / p95 | Fixed4M targets at6M median / p95 |
| --- | --- | ---: | ---: | ---: |
| Openalex | Overview | 52,474 / 1,984,745 | 61,297 / 2,961,353 | 78,752 / 2,976,961 |
| Openalex | Aligned2D | 57,559 / 2,074,992 | 63,919 / 3,047,908 | 86,553 / 3,112,871 |
| Openalex | Aligned3D | 53,586 / 2,102,534 | 57,691 / 3,112,473 | 80,255 / 3,153,912 |
| Monet | Overview | 1,879 / 1,727,799 | 2,614 / 2,515,734 | 2,821 / 2,590,911 |
| Monet | Aligned2D | 1,887 / 1,870,543 | 2,615 / 2,713,339 | 2,838 / 2,805,560 |
| Monet | Aligned3D | 1,120 / 1,929,429 | 1,542 / 2,858,204 | 1,682 / 2,894,235 |

Aligned3D improves mean/tight recovery, but its current6M inverse90 p95 is descriptively worse than aligned2D and the overview on both sources. Its median is57,691 candidates on OpenAlex and1,542 on MONET, versus p95 values above3.11M and2.85M. Coverage and eventual reachability do not imply a practical neighborhood-browsing cost. This leaves an explicit severe-tail problem even where average3D quality is useful.

The fixed4M source-radius quartiles contain1,024 development families each. In the densest original quartile, aligned3D fixed-target B15 losses are1.523pp OpenAlex /3.965pp MONET, versus0.319pp /0.729pp in the sparsest quartile. At B2000 the pattern differs, especially on MONET. These source-defined descriptive strata do not establish a causal density mechanism or comparable starting quality; their full changes and turnover remain in the summary artifact.

At6M, aligned3D B15 on the separate512-query fittedA/B/C panels is2.044%/1.589%/1.823% OpenAlex and6.224%/5.768%/4.948% MONET. A was used by the2M basemap trunk/heads; B/C and development were not. Calibration remains previously exposed. These small-panel point estimates have no new uncertainty claim. MONET also retains its upstream frozen6M PCA and known-support-union exposure caveats; basemap-heldout is not wholly pipeline-unseen.

The new2M tail has a similar aggregate map extent: aligned3D RMS is12.536 versus12.543 for the old4M OpenAlex prefix, and24.779 versus24.770 for MONET. Aggregate extent is not local-neighborhood fidelity. The old4M/query byte identities establish unchanged stored placement only for this fixed model and nested population. Full centroid, radius, source-cutoff and normalized map-neighborhood density records are retained. A legacy genericE1 density-scope sentence in the original score metadata is explicitly clarified in the summary: these D1 maps are globally searchable common-frame maps. No numerical record is rewritten.

## Four separate judgments and next observation

**Validity:** all registered source/target/map profiles and paired analyses are complete, with exact inherited rank/tie arithmetic and full target identities. Two metadata packaging issues were repaired without changing target arrays or map coordinates; failed costs remain charged. **Mechanism:** added competitors impose substantial fixed-budget losses; target turnover partly offsets the current-truth loss, while broad fractional budgets retain much of the existing structure. **Utility:** aligned3D provides an improved tight/broad tradeoff relative to the overview in these two spaces, but absolute tight recovery and severe tails remain limiting. Raw3D has lower1%-budget recovery than the overview on both sources, so this qualified benefit is specific to aligned3D. LowB15 alone does not reject global-overview visualization, whose semantic and interaction utility was not tested here. **Promotion:** unassessed; all evidence is exploratory and conditioned on fixed fits and exposed roles.

The next discriminating observation is whether a changed persistent architecture improves local ordering and tail behavior at matched support, work and reference identities. F4 tests sharing/capacity allocation without a chart-dependent point function; S5 conditionally tests a narrower3D anchoring tradeoff. Neither replaces a genuine learned-multiscale control. Simply adding more reference points or showing unchanged coordinates would not answer the remaining capacity question.6M is an observed operating point, not full-corpus or universal capacity.

![Density change at fixed budgets](../figures/d1-fixed-target-density-change.png)

![Complete6M budget profile](../figures/d1-six-million-budget-profile.png)

![Typical and tail retrieval costs](../figures/d1-inverse-tail-cost.png)

[Complete saved-profile summary and invariants](/data2/latent-basemap-research/seams-20261105/density/complete-summary/result.json) · [OpenAlex paired uncertainty](/data2/latent-basemap-research/seams-20261105/density/openalex-uncertainty/result.json) · [MONET paired uncertainty](/data2/latent-basemap-research/seams-20261105/density/monet-uncertainty/result.json). [Independent complete-result scientific review passed](../reviews/D1B-complete-scientific-review-v1.md).

Completed D1/D1B task receipts, including failed attempts, source prefixes and summary/figures: **4.2630 CPU-core hours and0.0939 GPU-stage hours**. Measured manager/review metadata work is charged separately in the campaign ledger; inherited production remains separately attributed. Full-path admission forecast was14.954CPUh/.223GPUh, not spending.

## Earlier dated admission and repair history

### Initial assessment, superseded by the complete comparison above

The registered comparison keeps five fixed maps on both sources: overview, raw local2D/3D in a common frame, and similarity-aligned2D/3D. It separates current6M source targets from the original4M targets competing in the larger6M candidate pool. Existing coordinates are reused exactly. The complete quality and tail profile, not only a projection, is required.

Both100k source-construction prefixes completed, with original canonical arithmetic verified. No6M quality outcome has been obtained. The first full-path forecast is14.954CPU-core hours and0.223GPU-stage hours, above the initial14CPU-hour study allocation. Combined with the current conservative unfinished-work reservations it also exceeds the60CPU-hour tranche ceiling. The original cost-limited admission record remains intact. This is a resource constraint, not evidence against population growth or the map family.

I will reforecast using completed matched costs as the higher-priority seam work resolves. A faster exact evaluation path or a prospective reallocation within the unchanged global ceiling may permit the complete roster. No source, dimension, target mode or adverse result will be dropped to manufacture admission. The current operating range remains2M/4M until this comparison is completed.

[Registration](../registrations/D1-v1.json) · [Scientific review](../reviews/D1-registration-review-v1.md) · [Original complete-path cost admission](/data2/latent-basemap-research/seams-20261105/reports/D1-admission.json).

## Prospective D1B resource continuation

A separate resource identity proposes a16CPU-hour inclusive study ceiling within the unchanged60CPU-hour tranche ceiling. It preserves the original14-hour cost-limited record and the complete scientific roster. A periodic cost-only check can admit the comparison when all remaining work plus closeout fits; it will not start6M numerical work piecemeal. Independent registration review is pending. This does not claim a6M result or promise admission.

[Resource continuation](../registrations/D1B-v1.json).

## Complete roster admitted, November 5 at 23:58 UTC

The cost-only recheck admitted the full registered D1B comparison after higher-priority work settled. Its own forecast remains14.954 CPU-core hours and.223 GPU-stage hours. Completed spending plus the complete remaining comparison and all other reservations forecast58.293 CPU-core hours, below the59.5-hour admission threshold that preserves a further half hour for closeout. The unchanged global ceilings remain60CPU/11GPU hours. Forecasts are not actual spending or guaranteed completion.

Both sources and all five frozen maps remain included, with current6M source truth and fixed4M-target competition profiles. CPU source-tail preparation has started; no6M quality result was available at admission. Existing4M coordinates remain fixed. Original D1 and earlier D1B cost-limited records are preserved; none was a scientific rejection.

[Successful complete-path admission](/data2/latent-basemap-research/seams-20261105/reports/D1B-admission.json).

## Source targets and projection complete, November 6 at 00:33 UTC

Both sources now have exact6M truth and all five fixed-map projections. Old4M coordinates and query coordinates are reused byte-for-byte; this construction preserves their positions and does not test stability after a model update. The current and fixed-target retrieval profiles remain pending.

Among the4096 exposed development queries, mean old/current target-mass overlap is **66.889% OpenAlex /66.755% MONET**. The median is66.667% on both sources; p05/p95 are46.667%/86.667%. Thus roughly a third of nearest-neighbor target mass changes as the clean reference pool grows. A current-target quality decline alone cannot identify new-competitor pressure; the paired fixed-target panel is required. These are descriptive nested-population observations, without an uncertainty or natural-arrival claim.

The first target-packaging attempt used an incompatible nine-arrayFP64 metadata helper on the inherited five-arrayCUDA-FP32 cosine truth. It failed before scoring. The repair retains the original arithmetic and verifies every saved old target array by its original file hash; both repaired jobs completed. The failed attempts cost6.2464 CPU seconds, charged once. No truth or projection rerun was needed and no scientific recipe changed.

[OpenAlex target record](/data2/latent-basemap-research/seams-20261105/density/openalex-targets/result.json) · [MONET target record](/data2/latent-basemap-research/seams-20261105/density/monet-targets/result.json) · [Repair record](/data2/latent-basemap-research/seams-20261105/reports/D1B-target-packaging-repair-v1.json).


### Reference identity repair, November 6 at 00:54 UTC

Eight fixed-target score attempts stopped before rank outcomes because target packaging hashed uint32 reference IDs while exact-rank validation uses the same IDs cast to int64. Both replacement target packages now cross-check the canonical ordered reference, reference-set and query identities against current6M truth. All five inherited target arrays remain byte-identical. The failed score attempts cost 176.678442 CPU seconds, counted once in their receipts. Two unstarted old specifications were retired, and ten fixed-mode successors retain the unchanged maps, targets, budgets and output populations. Valid current-target scores, source truth and projections are reused. This implementation repair is not evidence about map quality.

[Immutable repair record and receipts](/data2/latent-basemap-research/seams-20261105/reports/D1B-reference-binding-repair-v2.json).
