# S1: frame, scale and visibility

## First observation: scale is a major part of disagreement

What did we test? Frozen per-chart transforms fitted on1024 previously exposed calibration points, then evaluated on4096 development queries and their unchanged seam-band subset. No heads were retrained. Both sources and2D/3D are included.

What changed? We separated rigid orientation/translation from positive isotropic scale and free/overview-anchored pair alignment. Global retrieval and fixed-geometry visibility are evaluated separately.

| Source | Dimension | Raw seam mean | Root-rigid mean | Root-similarity mean | Free rigid mean | Anchored rigid mean |
| --- | --- | --- | --- | --- | --- | --- |
| openalex | 2 | 4.3934 | 5.5002 | 0.2946 | 2.4615 | 3.1075 |
| openalex | 3 | 3.9808 | 4.8952 | 0.3407 | 2.1981 | 2.4019 |
| monet | 2 | 8.2321 | 9.8106 | 0.3313 | 5.9083 | 6.4605 |
| monet | 3 | 8.5744 | 9.7323 | 0.4002 | 5.1468 | 5.7491 |

Distances are normalized by inherited training overview RMS. Seam-band populations are514 OpenAlex and441MONET queries. These are same-point alternate-chart differences, not measured exact-boundary jumps.

What did we learn? Rigid frame choice alone does not explain away the disagreement: root-rigid makes the seam mean worse than raw in allfour cells. Free rigid pairing lowers disagreement but increases overview displacement. Positive similarity produces much lower seam error and overview displacement. A large part of the reported raw scale is therefore a frame/scale issue, rather than evidence by itself that useful local geometry cannot coexist.

How certain are we? Allfour registered root-similarity-minus-root-rigid seam-mean intervals show reductions; relative mean reductions are93.0–96.6%. Intervals are conditional on fitted heads,1024 calibration points and the frozen exposed seam-band families. Each calibration graph is connected. This does not establish seed robustness or behavior on all boundary points.

What remains unanswered? Global neighbor recovery, competition from other charts, exact crossing behavior and compatibility after joint learning. Per-chart similarity preserves within-chart order mathematically, but global comparisons can change substantially.

What observation separates the explanations? Compare full global profiles against raw/rigid/root controls, split retrieved outside-owner mass from lost owned-target mass, then train overlap/agreement with the fixed similarity gauge shared across controls. Measure actual hard and smooth served maps, local detail and overview movement together.

Validity: finite transformed saved coordinates and explicit sparse/degenerate policies; independent scientific registration passed. Mechanism: frame/scale contributor supported within this diagnostic. Application utility: pending global profiles. Promotion: unassessed.

Artifacts: [openalex 2D](/data2/latent-basemap-research/seams-20261105/seams/openalex-d2-diagnosis/result.json), [openalex 3D](/data2/latent-basemap-research/seams-20261105/seams/openalex-d3-diagnosis/result.json), [monet 2D](/data2/latent-basemap-research/seams-20261105/seams/monet-d2-diagnosis/result.json), [monet 3D](/data2/latent-basemap-research/seams-20261105/seams/monet-d3-diagnosis/result.json).

[Registration](../registrations/S1-v1.json) · [Review and preserved objections](../reviews/S1-registration-review-v2.md).

## Early global utility: MONET (22:19 UTC)

All MONET global profiles are available; paired intervals and OpenAlex profiles remain pending. In3D, raw/common-frame B15 is10.146% at2M and6.976% at4M. Root-similarity is10.531% and7.272%; global overview is5.332% and3.192%. B250/B2000 also increase under similarity versusraw at both tiers (2M58.711/83.594% versus57.368/82.640%;4M48.354/79.818% versus47.104/78.698%). Thus the large reduction in same-point chart discrepancy does not merely coincide with lower global retrieval on this source. Absolute tight-budget recovery remains weak and falls with density. This is an observed tradeoff profile, not proof of smooth crossings, promotion, or generalization across sources.

The next discriminators are paired-family intervals, OpenAlex profiles, learned overlap controls, and actualrouter-crossing paths. Root-rigid alignment worsens both disagreement and MONET retrieval relative to raw, reinforcing that rotation/translation alone is not the primary repair here.

## Paired global evidence: MONET (22:23 UTC)

At2,000,000 references, similarity3D minusglobaloverviewB15 is5.199pp, pointwise95%paired-family interval[4.837,5.568]pp. The1%budget difference is0.246pp[0.026,0.467].
At4,000,000 references, similarity3D minusglobaloverviewB15 is4.080pp, pointwise95%paired-family interval[3.783,4.380]pp. The1%budget difference is0.298pp[0.085,0.513].
These conditional intervals cover the exposed4096development families and savedfits, not trainingseed variability orconfirmation. Absolute B15falls from10.531% to7.272% with2Mto4Mgrowth. The fixedmap gain survives this tested density increase but does not establishcapacity beyond4M. OpenAlex stillpending.

## Baselines, dimensions and severe tails

The large similarity3D−L0gain mostlypredates alignment: rawMONET3D alreadygains4.814pp/3.784ppB15at2M/4M. Similarityadds only0.384pp/0.296pp overraw (descriptive pointcontrasts; the originalsavedpairedCI compares similaritywithrigid, notraw). In2D, similarity−L0B15is0.096pp[−0.189,0.386]at2M and0.197pp[−0.028,0.425]at4M; a useful2Dprimarybenefit isnotestablished. MONETsimilarity3D stillhaszeroB15recovery for40.58%ofqueriesat2M and50.46%at4M. Its90%-mass inversebudget median673/1120 hidesp95budgets954,635/1,929,429. These tails limit claimsaboutreliable tightretrieval.

S1profiles areglobalcommon-frame maps: the inheriteddensity.scope text beginning“ForE1” refers to independentnative-localframes anddoesnotdescribe S1globalserving. No rescoring isneeded to correctthis interpretation. Current2M/4Msource truthchangesalongwiththecandidatepool; D1'sfixed4Mtarget contrast isneeded to isolateaddedcompetitors. [Interim independent review](../reviews/S1-scientific-claims-review-v1.md).

## OpenAlex 2M global observation (22:40 UTC)

Aligned 3D B15/B250/B2000 recovery is 3.402/28.096/59.631%, compared with the overview's 1.540/18.089/52.386%. Raw 3D is 2.738/23.428/53.071%. Aligned 2D is 1.385/17.370/52.684%; the tight-budget improvement over the overview is absent at this point estimate. Thus the favorable 3D direction appears on both sources, but absolute recovery is much weaker for OpenAlex. Conditional paired intervals and the complete 4M profile remain pending.

This observation supports investigating compatibility and global competition. It does not establish reliable universal placement, natural arrival behavior, seed robustness or promotion. The exact-coordinate S1B decomposition and S4 coupling diagnostic will distinguish explanations more directly than another alignment-only sweep.

## Complete fixed-map findings — 6 November 2026 (independent review)

Both source uncertainty records are now complete. This section supersedes the earlier “OpenAlex/global profiles pending” statements while preserving those dated observations. It covers the original five frozen transformations, both dimensions, both reference tiers, all six budgets and the registered paired contrasts; it does not claim completion of the later learned-seam or serving studies.

**The 3D result transfers across these two fixed source representations; the 2D benefit does not.** Similarity3D versus the frozen L0 overview passes the separately registered B15 benefit and broad-budget/zero-recovery preservation components at both tiers on both sources:

| Source | References | Similarity3D B15 | Difference versus L0, pp [pointwise 95% CI] | Zero B15 recovery |
| --- | ---: | ---: | --- | ---: |
| OpenAlex | 2M | 3.402% | +1.862 [1.667, 2.061] | 69.043% |
| OpenAlex | 4M | 2.319% | +1.410 [1.252, 1.572] | 76.978% |
| MONET | 2M | 10.531% | +5.199 [4.837, 5.568] | 40.576% |
| MONET | 4M | 7.272% | +4.080 [3.783, 4.380] | 50.464% |

Those are relative improvements, not reliable tight neighborhoods. Most of the 3D advantage over L0 already exists in the raw learned-head map. Similarity adds 0.664/0.446pp B15 over raw on OpenAlex and 0.384/0.296pp on MONET at 2M/4M. The separately registered, adaptive [S1B exact-coordinate decomposition](S1B-learning.md) supplies the direct paired attribution: it primarily reduces other charts’ competitive intrusion around already-owned targets. Aligned maps recover no outside-owner B15 source mass in these development queries, although those references remain eligible. This is not new tight-budget cross-window connectivity.

For OpenAlex2D, similarity−L0 B15 is **−0.155pp [−0.293, −0.018] at 2M**, with zero-B15 **+1.685pp [0.244, 3.125]**. Its B250 and zero-recovery preservation components are unproven. At 4M its B15 difference is −0.0065pp [−0.117, 0.104], near L0, and the zero guard remains unproven. MONET2D likewise establishes no B15 benefit; its 2M B250 and zero guards, and 4M zero guard, are unproven. A failed margin does not by itself prove harm larger than that margin. The 2D repair substantially improves on raw stitched2D, but that is a weaker comparator than the overview.

**Local ordering and overview agreement can coexist here, within a precise scope.** Positive per-chart similarity preserves within-chart Euclidean ordering in real arithmetic; S1B finds zero common-frame versus native recovery term in the recorded means and paired intervals at all six budgets. That is finite evaluated recovery evidence, not a blanket bitwise invariant for arbitrary future points. It also does not validate cross-chart distances.

For 3D, similarity reduces mean development displacement from the overview from 2.952 to 0.125 overview-RMS units on OpenAlex and 7.286 to 0.137 on MONET. The remaining p95 displacements are 0.268 and 0.355. Mean absolute distortion of the original fixed query-pair distances falls to 0.092 and 0.118 RMS units. This is closer to the inherited overview, not proof that the overview is source-metric ground truth. Free rigid seam alignment instead increases overview displacement relative to root-rigid in all four cells; anchoring moderates that cost while leaving substantially more discrepancy than similarity. None of these outcomes establishes smooth router crossings. Residual similarity same-point seam means remain 0.341/0.400 RMS units for OpenAlex/MONET3D.

**Density exposes the reliability limit.** At 2M→4M, similarity3D fixed-B2000 recovery falls 59.631%→53.652% on OpenAlex and 83.594%→79.818% on MONET. At 0.1% of the population, the actual budget doubles from 2,000 to 4,000 and recovery instead rises to 62.598%/84.359%. Current source targets also change, so neither contrast isolates additional competitors.

The descriptive 90%-mass inverse-budget tails are especially limiting:

| Source, similarity3D | Median required budget, 2M→4M | p95 required budget, 2M→4M |
| --- | --- | --- |
| OpenAlex | 46,802→53,586 | 1,159,886→2,102,534 |
| MONET | 673→1,120 | 954,635→1,929,429 |

These are full-query left-CDF quantiles, not finite-only selected tails or confidence bounds. All source targets are eligible in the global maps and the recorded inverse outcomes are finite, yet many queries require an impractically broad search. Better mean retrieval or smaller visible point spacing is not a uniform tail guarantee.

**Validity:** both saved result rosters and paired source-specific bootstrap definitions are consistent in this metadata/source review. **Mechanism:** scale/frame repair and reduced foreign competition are supported for fixed heads; boundary motion and learned compatibility are separate. **Utility:** the 3D relative screens pass, 2D does not establish benefit, and absolute recovery/tails limit application claims. **Promotion:** unassessed. Intervals are pointwise on 4,096 exposed development families, conditional on the fixed heads, 1,024 calibration correspondences and supports; no seed, confirmation or universal-placement inference follows.

[Complete independent review](../reviews/S1-complete-claims-review-v1.md) · [OpenAlex uncertainty](/data2/latent-basemap-research/seams-20261105/seams/openalex-uncertainty/result.json) · [MONET uncertainty](/data2/latent-basemap-research/seams-20261105/seams/monet-uncertainty/result.json).
