# S6: compatibility and useful detail on actual unseen queries

**Complete saved-result interpretation, 6 November 2026.** Agreement reduces disagreement on real unseen boundary-band queries, including queries close to the training support. That reduction is not accompanied by a resolved hard-map B15 gain in either source or dimension. Broad-budget blend recovery improves, but the blends still recover less than their corresponding hard maps at the displayed budgets. Compatibility is a useful geometric property; these results do not establish reliable global detail.

This page was authored by the independent registration/evidence reviewer after auditing the saved results. The accompanying [evidence review](../reviews/S6-complete-claims-review-v1.md) records that authorship and awaits the manager's separate check/adoption; it is not independent external confirmation of this reviewer's own interpretation.

[Registration](../registrations/S6-v1.json) · [Prospective clarification](../registrations/S6-clarification-v1.json) · [Input identities](../registrations/S6-input-bindings-v1.json) · [OpenAlex result](/data2/latent-basemap-research/seams-20261105/natural-support/openalex-summary/result.json) · [MONET result](/data2/latent-basemap-research/seams-20261105/natural-support/monet-summary/result.json).

**1. Tested and changed.** S6 added nearest-support scans over the full existing 2M training rows and joined them to saved S2 disagreements and saved quality profiles. It changed no fitted map, source preprocessing, rank, truth, query, or serving implementation. O is the overlap control, OC adds agreement, and OCA adds the registered overview anchor. Local, global hard, and actual blended views remain distinct.

The roster is complete for both sources: 6,656 query positions, 42 saved profiles at 2M/4M references, both 2D/3D, and all six original budgets. The 42 profiles comprise 36 O/OC/OCA × local/hard/blend × dimension × reference-size combinations, four aligned-L1 controls, and two L0 controls. The full summaries retain coverage, conditional recall, eligible-but-missed mass, inverse-recovery distributions, source excess and source-density cohorts, not just the endpoints highlighted below.

Primary conclusions use the 4,096 development queries unseen by the current A-trained trunk/heads. The other panels remain separate: 512 fitted-A queries, 512 each from the B/C roles unseen by this A model, and 1,024 exposed calibration queries. Identical training IDs are excluded from nearest support; fitted-A is not reclassified as unseen. MONET retains its inherited separately fitted 6M PCA and known 8M PCA/trunk-support union; upstream encoder exposure is unknown. No protected confirmation/reserve arrays were accessed.

**2. Learned.** The discrepancy is not confined to synthetic paths. Band membership uses the inherited frozen root margin ≤0.2, rather than observed poor quality. These are observed queries, not trajectories or a temporal arrival sample.

| Source | Development band / nonband N | Calibration band N | Median global angular support distance: development band / calibration band | Development band N by calibration support quartile, closest first |
| --- | ---: | ---: | ---: | --- |
| OpenAlex | 514 / 3582 | 152 | 0.8769 / 0.8572 | 124 / 124 / 156 / 110 |
| MONET | 441 / 3655 | 104 | 0.5779 / 0.5582 | 120 / 85 / 97 / 139 |

Thus the natural band queries have broadly calibration-like support summaries. This is especially informative after S3C's angularly distant MONET synthetic crossings. It does not prove manifold membership or comparable local training exposure. Pair-specific training-seam support exists for every development-band query, but pair-specific calibration controls are sparse: 4 OpenAlex and 11 MONET band queries have no calibration-band query with the same owner pair. Across all development queries those counts are 293 and 582; pair-specific training support is undefined for 14 and 122 queries, respectively, all outside the band. Undefined and empty groups remain in the records.

Same-point first/second-head gaps are normalized by the original root RMS. They are not measured router-crossing jumps. The following paired intervals concern absolute continuous gaps, not each arm's own tail threshold.

| Development band | Mean gap O → OC → OCA | OC−O mean gap, pointwise 95% interval | OCA−OC mean gap, pointwise 95% interval |
| --- | ---: | ---: | ---: |
| OpenAlex 2D | 0.3063 → 0.1283 → 0.0946 | -0.1780 [-0.1962, -0.1611] | -0.0337 [-0.0387, -0.0289] |
| OpenAlex 3D | 0.3640 → 0.1261 → 0.1028 | -0.2379 [-0.2535, -0.2231] | -0.0233 [-0.0260, -0.0207] |
| MONET 2D | 0.3222 → 0.0980 → 0.1074 | -0.2241 [-0.2405, -0.2084] | 0.0094 [0.0040, 0.0147] |
| MONET 3D | 0.3930 → 0.1605 → 0.1257 | -0.2325 [-0.2482, -0.2172] | -0.0348 [-0.0430, -0.0269] |

OC lowers the mean gap in all four source/dimension combinations and in all 16 source/dimension/support-quartile band comparisons. This includes the closest-support quartile: 3D means fall from 0.3893 to 0.1048 on OpenAlex (N=124) and from 0.4318 to 0.1470 on MONET (N=120). Their hard B15 changes remain unresolved: 0.000pp [−0.968, 1.022] and −0.833pp [−2.278, 0.722]. All 16 corresponding hard B15 quartile intervals contain zero. This is not evidence of equivalence or proof that agreement cannot help.

![Saved median band disagreement by calibration-defined training-support quartile](../figures/s6-natural-support-disagreement.png)

The gap remaining under OC is also broadly typical of its own calibration band: 3D means are 0.1261 versus 0.1314 on OpenAlex and 0.1605 versus 0.1637 on MONET. A separate arm-specific calibration-p95 exceedance is relative atypicality, not an absolute gap comparison. For example, OpenAlex 3D OCA has a smaller band mean gap than OC, yet slightly more queries exceed its own threshold (4.09% versus 3.89%). Threshold values use the frozen floor-index convention; descriptive distribution tails use the separately registered left empirical quantile.

At 2M references, gap reduction does not translate into a resolved hard B15 gain in the band. Values below are percentage-point differences; positive retrieval values are better.

| Development band, OC−O | Hard B15, pointwise 95% interval | Hard B2000, pointwise 95% interval | Blend B2000, pointwise 95% interval |
| --- | ---: | ---: | ---: |
| OpenAlex 2D | -0.298 [-0.636, 0.052] | -2.049 [-2.905, -1.232] | 2.802 [1.492, 4.086] |
| OpenAlex 3D | 0.000 [-0.363, 0.376] | -0.532 [-0.986, -0.091] | 5.525 [4.449, 6.628] |
| MONET 2D | -0.181 [-0.756, 0.393] | -1.179 [-1.769, -0.650] | 3.658 [2.570, 4.853] |
| MONET 3D | -0.393 [-1.013, 0.227] | -0.136 [-0.454, 0.181] | 2.963 [2.237, 3.794] |

The blend gains are real conditional comparisons between the saved OC and O blends. They are not wins over hard selection. For 3D band queries, OC hard/blend B15 is 4.021%/2.789% on OpenAlex and 10.763%/9.539% on MONET; B2000 is 57.406%/55.253% and 80.030%/77.793%. These within-arm comparisons are descriptive point values here, not an additional S6 interval family. MONET's 3D OC−O blend B15 interval is positive (+0.726pp [0.045, 1.436]); that limited result does not erase the hard-versus-blend deficit.

![Saved paired OC-minus-O hard B15 changes in band and nonband support strata](../figures/s6-natural-support-quality.png)

Anchoring is not uniformly beneficial. It raises the MONET 2D band gap by 0.0094 [0.0040, 0.0147], while lowering it in the other three cases. On MONET 3D it lowers band disagreement but raises nonband disagreement by 0.0186 [0.0158, 0.0215]. Across all development queries, OCA−OC hard B15 is −0.339pp [−0.539, −0.132] and zero-B15 incidence rises 1.245pp [0.220, 2.271]. The latter supports an increase, not a proven increase exceeding 1pp. OpenAlex has no resolved all-development 3D hard B15 anchoring loss. These are fixed-run, source- and dimension-specific tradeoffs.

Absolute recovery and its lower tail still limit usefulness. The following OC hard-map values use all 4,096 development queries; arrows show 2M → 4M clean references.

| Source/dimension | B15 recovery, % | Zero B15, % | Median inverse90 budget | p95 inverse90 budget |
| --- | ---: | ---: | ---: | ---: |
| OpenAlex 2D | 1.519 → 0.926 | 83.105 → 89.331 | 42,177 → 53,173 | 1,149,841 → 2,156,948 |
| OpenAlex 3D | 3.717 → 2.533 | 66.724 → 74.463 | 38,672 → 46,966 | 1,137,499 → 2,160,730 |
| MONET 2D | 5.793 → 3.605 | 58.813 → 68.286 | 1,013 → 1,738 | 967,808 → 1,943,063 |
| MONET 3D | 11.190 → 7.832 | 38.550 → 47.925 | 642 → 1,071 | 979,341 → 1,955,710 |

Hard-map coverage is one and these global inverse90 values are finite; their very large upper tails therefore remain a retrieval problem, not an undefined-value convention. Local coverage has a different limitation: 3D band local coverage is 0.694 on OpenAlex and 0.881 on MONET, with inverse90 unreachable fractions 66.93% and 28.80%. Those owner-eligibility ceilings are shared by the local arms and are not limits on global views. The 2M→4M comparison changes target identities, competition, and proportional candidate budgets while reusing map coordinates. It is not map movement or an isolated competitor-pressure experiment.

**3. Certainty.** The evidence audit reconciled all 42 profile bindings per source, 314 cohort records per profile, role/support/pair partitions, and all 40 unique primary endpoints ×15 cohorts =600 intervals per source. The endpoints are continuous gap plus local/hard/blend B15, B2000, and zero B15 for both OC−O and OCA−OC at each dimension. The audit independently reconciled every saved point contrast with the corresponding saved cohort means (maximum discrepancy <1.3×10⁻¹⁵); it did not rerun ranks, support scans, model inference, or bootstrap draws.

Each interval uses the frozen 8,192 paired whole-family resamples and sorted indices 204/7987. All primary groups are nonempty, their families are distinct in this realized query pack, and no primary draw has a zero denominator. The smallest band support stratum has 85 queries. The 1,200 intervals across both sources are pointwise, conditional on these fits, fixed thresholds, and previously exposed families. They are not simultaneous bounds, training-seed robustness, a fresh confirmation sample, or causal support effects. Calibration-threshold estimation uncertainty is not resampled. Many secondary pair/source-density cells are sparse or empty and carry no comparable evidential strength.

Distances use the inherited native FP32 scan arithmetic, with tiny negative squared distances clamped before exclusion; this review did not establish an independent exact-distance oracle. The support metric is a descriptor of these embeddings, not a learned-manifold certificate. Arm-specific gap-tail prevalence cannot rank absolute compatibility; continuous paired differences can. Large nonband alternate-head gaps describe off-window extrapolation, not the rate or size of natural crossing events.

**4. Unanswered.** Nearby training support does not reveal whether a query received adequate graph-neighbor, agreement, or cross-owner relational supervision. Support, source radius, owner pair, and baseline difficulty can jointly determine both disagreement and recovery. The saved association cannot tell whether improving one would cause the other to improve. S6 also does not resolve single-point serving arithmetic, temporal stability, unseen-source transfer, optimal anchor strength, or a universal 2D/3D representation limit.

| Judgment | Scoped conclusion |
| --- | --- |
| Validity | The registered saved-result diagnostic is complete and internally consistent in this metadata/source audit; no new arithmetic replay was performed. |
| Mechanism | A synthetic-path-only account is weakened. Compatibility differences persist on actual unseen band queries with calibration-like support; OC reduces continuous disagreement even in nearby-support strata. |
| Utility | Lower disagreement alone has not established hard B15 benefit. Some broad blend gains coexist with worse absolute blend recovery, heavy global tails, and source-specific anchoring costs. |
| Promotion | Unassessed. There is no S6 advancement, rejection, or new-fit gate; no family is rejected. |

**5. Next discriminator.** Do not buy more agreement solely because it makes the gap plot smaller. The useful next evidence is whether the already prioritized capacity/relational work improves hard recovery and zero/tail behavior at comparable roles and budgets while preserving compatibility. A hard-recovery gain without a corresponding gap reduction would weaken gap minimization as the principal utility target; a gain concentrated in cross-owner relations after matched supervision would favor missing relational constraints. Further gap reduction without those gains would favor examining retrieval/capacity/objective limitations instead. These are interpretation criteria for separately registered work, not a new experiment, admission, or claim that S6 identified the cause.

The seven S6 task receipts sum to **57.935943 CPU seconds and 20.024036 GPU-stage seconds**, including the initial incomplete metadata attempt and its completed successor. This subtotal excludes separately charged registration/manager/review work. The current evidence review is charged once at [its accounting record](/data2/latent-basemap-research/seams-20261105/accounting/S6-complete-claims-review-v1.json), with unmetered overhead disclosed.

The prospective page's admission history is retained: admission completed at 03:12:56 UTC after an initial metadata task was stopped by a fixed checkpoint-margin bug. The proportional-margin repair preserved the science, budgets, and failed-attempt accounting. That interruption was not evidence against the support hypothesis. The previous prospective page is identified by SHA256 `50cd3f9ac6bf62eb2b9723ffdb8d968df96558c9c41839ed0efe9399820dc034`; immutable registration and admission receipts preserve the underlying record.

Manager adoption, 2026-11-06T04:04:48.787878+00:00: the separate [manager evidence check](../reviews/S6-manager-adoption-v1.md) adopts the completed interpretation within the stated scope. The original reviewer-authored page hash is preserved in that record.
