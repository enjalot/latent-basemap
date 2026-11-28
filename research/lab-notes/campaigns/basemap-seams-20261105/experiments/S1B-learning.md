# S1B: what did alignment change in global retrieval?

The first global scores suggest that most 3D improvement comes from the learned local head. Alignment adds a smaller gain. The original native-local versus global comparison mixes competitor exposure with finite coordinate arithmetic.

This adaptive diagnostic holds the saved common coordinates exactly fixed when comparing global and owner-restricted candidate pools, on both sources, dimensions and reference sizes. It decomposes the global change into recovered outside-owner mass, loss among owned targets, and the separate finite-frame change from native local coordinates. The identity is Δglobal = Δoutside + Δcompetition + Δfinite-frame; no term is silently assumed zero.

Independent registration review passed before these 16 additional profiles. The continuation was selected after exposed MONET results and is exploratory. Cost forecast is 1.251 CPU-core hours, capped at 1.333; no GPU stage. Both source decompositions are complete. A gain from competitor exclusion would favor better global placement or separation, while new cross-owner recovery would support a different mechanism. Neither mechanism alone establishes smooth transitions or promotion readiness.

[Registration](../registrations/S1B-v1.json) · [Review](../reviews/S1B-registration-review-v1.md).

## MONET decomposition (2026-11-05 22:53 UTC)

Holding coordinates exactly fixed when expanding the candidate pool confirms a specific alignment mechanism. Similarity versus raw improves recovery of owned targets by the following amounts at B15, while outside-owner recovered mass is observed as zero in all four pairs:

| Dimension | References | Reduced competitor loss at B15 (pp; 95% CI) | Change in outside-owner B15 recovery |
| --- | --- | --- | --- |
| 2D | 2M | +2.287 [2.098, 2.484] | 0 |
| 2D | 4M | +1.442 [1.300, 1.589] | 0 |
| 3D | 2M | +0.384 [0.308, 0.464] | 0 |
| 3D | 4M | +0.296 [0.238, 0.358] | 0 |

The common-minus-native recovery component and its similarity-minus-raw contrast are zero at all six recorded budget means and paired intervals in these MONET results. No finite-frame correction is needed for the reported recovery attribution in this evaluated scope. This is not a blanket bitwise guarantee for arbitrary future points or coordinates.

The global3D B15 penalty from foreign competitors is0.384/0.296pp for raw maps and zero at these recorded means for aligned maps. The 2D penalty falls from2.297/1.453pp to0.010/0.011pp. Thus alignment mainly restores the existing owner-chart ordering in a common map here. It does not create new tight-budget cross-window recovery.

There is a broader-budget tradeoff too: at1%N, aligned3D recovers0.055pp [−0.109, −0.007] less outside-owner mass than raw at2M and0.067pp [−0.122, −0.016] less at4M. Its total global gain still comes from reducing the larger owned-target loss. Keeping the complete profile prevents interpreting lower seam error as uniformly better neighborhood connectivity.

These intervals are conditional, pointwise, 8,192 paired-family resamples on the fixed fits and exposed4,096 development families. The diagnostic was chosen after seeing aggregate MONET results, so it is adaptive exploration. The OpenAlex extension below tests whether that attribution transfers across sources. Neither continuity, broader population reliability nor promotion is established.

Next observation: do overlap and agreement actually recover cross-owner relationships while preserving native chart quality, and what happens at actual router crossings? S2/S3/S4 address those questions independently of this frame repair.

[MONET exact decomposition and source bindings](/data2/latent-basemap-research/seams-20261105/visibility/monet-decomposition/result.json).

## OpenAlex extension: the same tight-budget mechanism

The complete OpenAlex decomposition also attributes the alignment gain to reduced competition for owned targets.

| Dimension | References | Reduced competitor loss at B15 (pp; 95% CI) | Outside-owner B15 change (pp) |
| --- | --- | --- | --- |
| 2D | 2M | +0.758 [0.675, 0.845] | −0.0016 |
| 2D | 4M | +0.487 [0.423, 0.553] | 0 |
| 3D | 2M | +0.664 [0.584, 0.747] | 0 |
| 3D | 4M | +0.446 [0.387, 0.506] | 0 |

Aligned maps recover zero outside-owner B15 mass in these 4,096 queries. Raw 2D at 2M has a small nonzero value (0.0016 percentage points); the other raw cells are zero. The frame-arithmetic component again has zero recorded mean and interval at all six budgets. Thus both sources support a common tight-budget explanation: alignment mainly reduces foreign competitors’ rank intrusion on neighbors already ordered by the local head. Those competitors remain globally eligible. It does not establish useful new cross-window B15 recovery.

Broader-budget behavior is source- and dimension-dependent. OpenAlex 2D at 4M gains 0.143 percentage points of outside-owner recovery at the 1% budget [0.033, 0.264]; its 2M interval includes zero. OpenAlex 3D outside-owner changes at that budget are near zero with intervals spanning zero, whereas MONET 3D loses a small amount. The full profile therefore matters more than a single label such as improved connectivity.

**Validity:** exact same-coordinate candidate-pool comparisons and recovered-mass identities are complete. **Mechanism:** reduced foreign competition explains the observed tight-budget alignment gains across both sources. **Utility:** alignment improves observed global recovery relative to raw maps at the reported budgets while retaining the local head’s mathematical within-chart ordering. This is a budget-specific ranking result, not validated global geometry or a pass of every utility guard; absolute quality, tails and source-specific broad-budget effects remain limiting. **Promotion:** unassessed; all outcomes are adaptive exposed-development evidence.

S4B will use the already saved S2 profiles to distinguish recovery of same-owner, shared-membership cross-owner and unshared cross-owner targets. This can show where agreement changes useful recovery; it cannot alone identify which training edges caused that change.

[OpenAlex exact decomposition and source bindings](/data2/latent-basemap-research/seams-20261105/visibility/openalex-decomposition/result.json).
