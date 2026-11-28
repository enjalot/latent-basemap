---
title: "What should a good map preserve?"
description: "Finding neighbors, interpreting space, and keeping a familiar layout require different measurements."
series: "Research explorations"
order: 1
tags: [research, explorations]
---

For a reader inspecting images, a useful first question is whether nearby map points resemble the point they selected. For a reader comparing regions, the question is whether the arrangement preserves broader relationships. For a returning reader, familiar positions may matter as well.

Our current measurements cover parts of these tasks. They do not yet amount to a user study, and the thresholds we use to advance experiments are operational choices rather than universal definitions of quality.

## Finding encoder neighbors

For each query, choose its 15 nearest reference points in the original encoder space. B250 is the fraction of those 15 recovered among the closest 250 map points. B2000 allows a larger inspection budget. The encoder supplies a reproducible similarity target; it does not supply human relevance labels.

Earlier notes used **FFR** for a related fixed-fraction neighbor-recall convention. We should treat that abbreviation as project terminology, not present it as an established universal metric. A fixed fraction and a fixed candidate count also ask different questions: 0.1% means 250 candidates in a 250K reference but about 103,816 candidates in our full image corpus.

:::figure{id=exploration-reference-curves}
### Holding the projector fixed while the reference grows
Switch between a fixed inspection budget and a fixed fraction. Each tier uses the same 900 source-balanced queries, excludes them from the reference, and computes its own encoder neighbors. Hover a plotted point for its value.
:::

At full-corpus B250, the existing 12M PCA 3D head recovers 10.44%, compared with 5.54% for its 2D counterpart. Their training histories also differ, so this comparison does not isolate dimensionality. The new 2M and 4M full-encoder heads are now included; their half-strength versus ordinary B250 differences are not established on this panel.

## Distinguishing preservation from interpretation

[Rank-based evaluation](https://perso.uclouvain.be/michel.verleysen/papers/neurocomputing09jl.pdf) distinguishes neighbors introduced by a projection from original neighbors that it separates. We need both directions. A high score averaged over the corpus can also conceal a concentrated failure, such as a collapsed semantic region.

Local-size correlation asks whether relatively sparse and dense encoder neighborhoods remain relatively sparse and dense on the map. It does not validate the distances between distant clusters. A visually thin cloud is not automatically a bad neighborhood; its encoder neighbors may still be recovered accurately.

Global distance correlation and reconstruction scores add other views. We already found that a global reconstruction score near one can coexist with only about 1.5% of encoder variance reconstructed from a map. Even the best rank-three linear reconstruction on that panel captures only 3.71%, so the normalized score has a compressed range.

## What a passing experiment currently means

A pass means that a particular intervention met its recorded improvement threshold and its retention guards on a particular evaluation. It does not automatically mean that the model is ready for public use. The 4M scale experiment passed development screening but failed a fresh-query sparse-neighborhood guard.

The current thresholds are recorded engineering preferences: for example, allowing a 0.5-point aggregate recall loss or requiring a particular radius-correlation gain. The literature does not make those values universal. A point estimate inside a retention margin is also not the same as a confidence interval demonstrating non-inferiority.

We now distinguish three decisions. **Target improvement** asks whether the intervention helped the property it was designed to help. **Retention screening** asks whether its other costs stayed within the recorded limits. **Demo readiness** additionally requires a fresh evaluation, a usable inference path, and qualitative inspection. An experiment can teach us something useful while failing its screen.

## Looking across neighborhood sizes

The new rescore evaluates 13 existing heads on one previously inspected, source-balanced panel of 1,800 points. Each query is compared with the other 1,799. It adds paired Trustworthiness and Continuity curves and a chance-adjusted neighborhood-overlap curve, R_NX. Unlike B250, which searches for 15 encoder neighbors among 250 map points, this curve compares K encoder neighbors with K map neighbors. Trustworthiness is a normalized rank penalty, not the percentage of displayed images that a person would judge relevant. The aggregate weights each neighborhood size by 1/K; it is not a percentage of information preserved. The [reference implementation](https://raw.githubusercontent.com/cran/dimRed/master/R/quality.R) makes that weighting explicit.

:::figure{id=exploration-metric-curves}
### The answer depends on what we ask the map to preserve
Compare neighborhood sizes and include the controls. The curves use a small common panel, whereas the earlier inspection-budget figure uses separately defined references up to the full corpus.
:::

The 2M half-strength map improves the overlap aggregate by 0.0041 and the 4M half-strength endpoint by 0.0054 relative to their matched ordinary maps. Their descriptive paired intervals exclude zero on this panel. The benefit is not uniform across scales: the 4M map also has a small continuity loss at K=500. These are new diagnostics on development data, not fresh confirmation, and the 4M sparse-region failure remains a failure.

A more striking result comes from the controls. A random 3D map has almost zero chance-adjusted neighbor preservation, yet its fitted distance stress is **0.390**, lower than the trained maps' roughly **0.40–0.46**. Even [correcting stress for coordinate scale](https://arxiv.org/html/2408.07724v1) does not make it a sufficient measure of a useful map. We will not promote a head on stress alone.

## A shape improvement that made neighborhoods worse

The 2D shape-floor experiment provides a useful cross-check. It reduced excessively thin local clouds by 13.7%, but failed its original continuity and sparse-region guards. A rescore of its saved outputs now finds an overlap-curve aggregate loss of 0.0061 against the matched continuation, with a descriptive paired interval of [−0.0085, −0.0036]. Trustworthiness at K=15 falls by 0.0097. Select the 300K shape experiment in the figure to compare it with its parent and matched control.

B250 was almost unchanged in that experiment. The added measurements make the cost clearer: making clouds less thin did not preserve the same neighborhood relationships. The original failure remains intact; these are additional diagnostics on the same exposed panel, not a new confirmation study.

## Exact piles and misleading averages

When many points have identical coordinates, a nearest-neighbor routine still has to choose an order. A stable sort can make that order depend on row identity. Our new scorer averages over compatible exact-tie rankings instead. We verified it against exhaustive small examples, independent formulas, and random and constant controls. The trained heads happen to have no exact distance ties on this 1,800-point panel; the [full-corpus collapse census](/explorations-collapsed-points) shows why a small average-quality panel cannot replace targeted failure analysis.

High scores also do not certify that visible clusters mean what readers think they mean. [Machado and colleagues](https://diglib.eg.org/items/ade3539c-d3a4-4cf9-857a-d64c26cf6ac6) construct misleading projections with competitive scores. We will keep fixed-identity neighborhood views and thumbnail inspection alongside the numerical comparisons. Source and language labels remain reporting strata, not assumed semantic clusters: [classes need not be clusters](https://arxiv.org/abs/2308.00278).

## “Global” can refer to different properties

A separate pilot pulled a trained 3D map toward a reference made from three principal components. Under the stronger setting, the fraction of encoder variance linearly recoverable from the map rose from 1.70% to 2.29%. Yet pairwise distance-order correlation fell from 0.165 to 0.096, and neighborhood guards failed. Neither tested strength qualified to advance.

These measurements answer different questions. More linearly recoverable variance does not imply a more faithful ordering of distances between images. We will not select a global-map recipe by treating those quantities as interchangeable.

## When more fitting improves only one score

The latest finishing experiments make this distinction concrete. Inspection-budget recall below uses the 250,000-point reference; the multiscale overlap and Continuity measurements use the separate 1,800-point panel.

| Comparison | B250 recall change | Multiscale overlap change | Continuity change |
| --- | ---: | ---: | ---: |
| 300K head: gentler versus higher learning rate, same extra training | +0.90 percentage points | +0.00810 | +0.00236 |
| 2M head: gentler versus higher learning rate, same extra training | +1.26 percentage points | +0.00219 | +0.00110 |
| 4M head: extra fitting versus its original endpoint | +1.65 percentage points | −0.00356 | −0.00663 |

In the matched 300K experiment, both heads started from identical weights and received 60,000 extra updates with fresh optimizers. The gentler rate improved multiscale overlap, with a paired 95% interval of [0.00498, 0.01127]. All retention guards passed, but the point gain remained below the recorded +0.01 advancement threshold. That is a useful positive finding within a failed screen.

The matched 2M follow-up did not reproduce the broader overlap benefit: its interval was [−0.00115, 0.00559]. Gentle finishing improved B250 by 1.18 percentage points over the original parent, but Trustworthiness fell by 0.00981, beyond the allowed 0.005 point loss. This is a failed retention guard; that comparison does not by itself establish statistical significance for the Trustworthiness decline.

The existing 4M finishing run tells a different story. Its multiscale overlap interval, [−0.00643, −0.00059], accompanies lower Trustworthiness and Continuity despite better inspection-budget recall. These are different training histories and reference populations, so the table does not isolate a scale effect or prove that one quality gain caused another loss. It does show why we cannot infer a better map from recall alone—or assume a small-head improvement transfers to a larger head.

These comparisons use previously inspected development data and one trained trajectory per condition. The intervals describe variation across those queries, not uncertainty across training seeds. Historical thresholds remain unchanged; neither result replaces a public map.

## Changing which negatives the model sees

A separate 2M test kept the parent, learning rate and extra training dose fixed, but disabled the ranked-negative policy. Multiscale overlap improved by **0.01705** over the ranked control, with a paired 95% interval of **[0.01463, 0.01948]**. Every recorded retention guard passed. B250 rose from 77.19% to 77.45%, while Trustworthiness and Continuity also improved.

There is an important qualification: turning off ranked sampling also removes its built-in repulsion multiplier and changes random-number consumption. The result supports that combined policy change; it does not identify uniform sampling alone as the cause. Local-radius correlation fell by 0.00563. That passes the 0.01 point-loss margin, but its interval [−0.01107, −0.00043] includes a larger loss. A passed guard is not a guarantee of noninferiority across repeated training runs.

The fixed 2M candidate then passed on 10,800 newly reserved queries: multiscale overlap improved by **0.01348**, with a paired 95% interval of **[0.01114, 0.01583]**, and all retention guards passed. Local-radius correlation also held on these queries. This is confirmation across queries from the same trained pair, not replication across training seeds. Before scoring, an encoder-distance audit caught a small FP32 discrepancy; exhaustive FP64 recomputation on the same inputs changed one neighbor set. We preserved the failed audit and kept the tolerance, query draw and model outputs fixed.

The 4M transfer test had a mixed result. Multiscale overlap improved by **0.01320** over its ranked control, but local-radius correlation fell by **0.01495** relative to the original parent, beyond the 0.01 retention margin. That experiment fails the combined screen despite its neighborhood gain. The full-corpus comparison below tests those two fixed 2M continuation heads against the audited original map. No public map has been replaced.

Restoring the lower base repulsion weight while retaining uniform sampling improved local-radius correlation by **0.00961**, with a paired interval **[0.00586, 0.01378]**. But B250 in the three sparsest evaluation deciles fell by **0.58 percentage points**, beyond the 0.5-point retention margin. The combined screen fails. Broad overlap changed little in point estimate; that is not a statistical equivalence claim. A final matched condition now tests ranked sampling with the higher base weight, completing the sampler/weight comparison.

## What changes when the reference contains 103.8M points?

The same heads can look much better against a small reference than against the full corpus. With 900 fixed query points excluded from every reference tier, we recomputed encoder neighbors at each size and scored the full projected maps. The table reports the fraction of those encoder neighbors recovered within 250 map neighbors:

| Reference size | Original | Ranked finish | Uniform finish |
| --- | ---: | ---: | ---: |
| 250K | 74.73% | 76.24% | 76.33% |
| 1M | 61.11% | 63.74% | 63.81% |
| 4M | 38.65% | 42.16% | 41.42% |
| 16M | 20.39% | 22.76% | 22.18% |
| 103.8M | 7.41% | 7.71% | 8.03% |

At full density, uniform beats ranked by a point estimate of **0.32 percentage points**, but the paired 95% interval **[−0.31, 0.91]** crosses zero. Its advantage over the original at this budget is also uncertain. The new-query confirmation on a 250K reference therefore does not establish an advantage for fixed-effort browsing across the full corpus.

If we instead inspect 0.1% of the full map—**103,816 points**—recall reaches 84.87% for uniform, compared with 83.86% for the original. That difference has a positive interval, but it answers a different question about a much larger inspection budget. We need to report both views. These are previously exposed queries and the same trained heads, not another independent confirmation. No public default changes follow from this diagnostic.

## What we measure next

A sampled cluster-reliability analysis can test whether apparent groups merge unrelated encoder neighborhoods or split related ones. [Steadiness and Cohesiveness](https://arxiv.org/abs/2107.07859) address that question more directly than point-neighbor averages. Their assumptions and cost need validation on our sampled image neighborhoods before their scores become decision criteria.

For stable updates, we will continue to report movement and neighbor quality together, distinguishing anchored, held-out, and wholly unseen points. A motion bound protects coordinates; it does not guarantee useful neighborhoods. Reused development queries and single training seeds remain explicit limitations rather than hidden inside a pass label.
