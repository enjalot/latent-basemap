# S7B: the cross-owner step has a local-objective cost

At the same saved model and AdamW state, the cross-owner mixture buys more progress on its cross objective while costing more of the base local objective than matched owned work. The mean tradeoff appears in all twelve source/dimension/state cells, including all four shared parents. It is a concrete local optimizer response under this recipe. It does not establish why the full S7 maps lost retrieval quality, prove convergence, or reject cross-owner supervision.

This analysis was prepared from completed producer evidence by the scientific analyst. The manager's independent adoption of this authored page is separate.

[Registration](../registrations/S7B-v1.json) · [OpenAlex summary](/data2/latent-basemap-research/seams-20261105/optimizer-probe/openalex-summary/result.json) · [MONET summary](/data2/latent-basemap-research/seams-20261105/optimizer-probe/monet-summary/result.json) · [S7 full comparison](/data2/latent-basemap-research/seams-20261105/relational/complete-summary/result.json)

## What changed, and what stayed fixed

For each source and dimension, the probe used the common F4 wide-1281 parent at 16,384 updates and the OWN and CROSS S7 endpoints after another 4,096 updates. Each of 64 frozen training packs was paired with an independently drawn evaluation pack from the same training law. The packs were reused across dimensions, states and policies. Each branch restored the native model and AdamW state before one real step:

- **BASE:** the original local loss alone.
- **OWN_MIX:** 80% BASE + 20% owned added loss.
- **CROSS_MIX:** 80% BASE + 20% cross-owner added loss.

The two mixtures share their added anchors, global negative endpoints and exclusions; the selected positive endpoint and its original graph weight differ. This controls the base reweighting and sampled negatives. It does not isolate an abstract owner label: edge length, weight, difficulty and the dual-eligible anchor population remain part of the treatment.

There were 2,304 disposable optimizer steps: two sources × two dimensions × three frozen states × 64 pack pairs × three policies. All 768 pack/state cells report exact restoration. No branch trained the next branch. All three evaluation losses were measured before and after each step; no development or unseen retrieval outcome entered this probe.

## The immediate tradeoff

The primary quantity is the **CROSS_MIX minus OWN_MIX change in BASE evaluation loss** at the same state. Positive means a greater base-objective cost. The cross-objective column uses the same contrast on CROSS_ADDED; negative favors the cross policy.

Every numeric loss column below is in **10⁻³ loss units**, not percentage points. The p05–p95 interval is an empirical range across 64 packs, **not a confidence interval**.

| Source | Output | Frozen state | Mean base cost | Base-cost p05–p95 | Positive packs | Mean cross-objective change |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| OPENALEX | 2D | PARENT | +0.141 | [-0.107, +0.421] | 52/64 | -3.530 |
| OPENALEX | 2D | OWN | +0.431 | [+0.052, +0.870] | 64/64 | -3.747 |
| OPENALEX | 2D | CROSS | +0.593 | [+0.189, +1.112] | 63/64 | -4.376 |
| OPENALEX | 3D | PARENT | +0.233 | [+0.048, +0.439] | 63/64 | -8.969 |
| OPENALEX | 3D | OWN | +0.764 | [+0.507, +1.004] | 64/64 | -10.940 |
| OPENALEX | 3D | CROSS | +0.841 | [+0.630, +1.128] | 64/64 | -8.232 |
| MONET | 2D | PARENT | +0.455 | [+0.173, +0.784] | 64/64 | -12.227 |
| MONET | 2D | OWN | +1.806 | [+1.325, +2.376] | 64/64 | -21.323 |
| MONET | 2D | CROSS | +0.542 | [+0.266, +0.812] | 64/64 | -3.075 |
| MONET | 3D | PARENT | +0.396 | [+0.117, +0.736] | 62/64 | -31.133 |
| MONET | 3D | OWN | +2.388 | [+1.939, +2.940] | 64/64 | -38.933 |
| MONET | 3D | CROSS | +0.798 | [+0.612, +0.991] | 64/64 | -8.680 |

The mean base penalty is positive in all twelve cells, with positive values in 752 of 768 pack/state comparisons. The relative cross-objective change is negative in all 768. These are repeated evaluations of shared packs and fixed states, not 768 independent population replications; the per-cell results are the relevant description.

A relative cost need not be an absolute increase. At the OpenAlex 3D CROSS endpoint, CROSS_MIX still reduces BASE by 0.000341 on average, but OWN_MIX reduces it by 0.001182. Conversely, a relative cross-objective gain need not be an absolute improvement: in that same cell, CROSS_MIX increases CROSS_ADDED by 0.000800, versus a 0.009032 increase under OWN_MIX. The full summaries retain absolute before/after losses and all policies.

![S7B local optimizer response](../figures/s7b-local-optimizer-response.svg)

The dots are means and the bars are empirical p05–p95 ranges. They are not uncertainty intervals for unseen-point performance.

## What clipping and gradient geometry do—and do not—explain

Active clipping is **not necessary for this one-step tradeoff**. No policy clipped in the OpenAlex 3D parent and OWN cells, or the MONET 3D OWN and CROSS cells; all four still show a positive mean base penalty. This does not establish that clipping was irrelevant during earlier training, or estimate the effect of changing the clipping limit. The retained optimizer histories already reflect their original training policies.

A negative gradient cosine is not necessary either. At the MONET 3D parent, the mean BASE–CROSS_ADDED gradient cosine is **+0.266** and is positive on 61/64 packs, yet CROSS_MIX has a greater base cost on 62/64 packs. Across all cells, mean actual CROSS_MIX-update cosine to the BASE update remains about **0.970–0.997**, despite the loss tradeoff. Similar parameter directions can have different task consequences.

The saved BASE training-gradient dot actual CROSS_MIX update is negative in every pack/state cell. It therefore predicts a local first-order decrease on that *training pack*, while finite changes on independently drawn evaluation packs often increase. That gap leaves sampling transfer, finite-step curvature and native AdamW preconditioning/history in play. It does not demonstrate a derivative error, and the available record does not separate those explanations.

The nominal 20% loss coefficient is also not 20% gradient influence. At the 3D parents, the mean weighted cross-to-base gradient-norm ratio is **3.00** on OpenAlex and **4.96** on MONET; the corresponding owned ratios are **1.37** and **1.58**. These are means of per-pack norm ratios, not ratios of mean norms or causal shares of an AdamW update. Original graph weights and task geometry make the components differently scaled.

## How this connects to S7

S7's completed fixed-run comparison has lower global B15 for CROSS than OWN in both dimensions and at both reference densities. At 2M, the differences are **−0.381/−1.115 percentage points** for OpenAlex 2D/3D and **−3.045/−4.601 points** for MONET. The corresponding registered pointwise 95% intervals are below zero. The 1% budget also favors OWN in all eight source/dimension/density cells. These are S7 application results; S7B introduces no new quality test.

On S7B's common evaluation packs, every CROSS endpoint has higher BASE and lower CROSS_ADDED loss than its parent, whereas every OWN endpoint has lower BASE loss. This agrees with the *direction* of an objective tradeoff. It is not a mediation analysis: endpoint weights and optimizer histories differ, the diagnostic packs are newly sampled rather than a replay of the fit trajectory, and base fuzzy loss is not the retrieval metric.

S7's contraction and nonrigid geometry changes remain separate observations. Pure common scaling preserves exact-real ranks, so contraction alone cannot explain a retrieval deficit. The full result may combine objective scale preference, nonuniform deformation, optimizer response and finite training. Neither low B15 nor these local losses alone rejects overview usefulness. These remain one-level shared functions built on a fixed trunk, not a test of genuine sharing across learned scales.

## The most useful next observation

Before a clipping or coefficient sweep, ask whether the cross objective's local advantage is largely a **scale bargain**: cross attraction prefers contraction while the base negative term resists it. A bounded, prospectively defined readout at the four common parent states could separate positive-attraction and negative-repulsion terms on these same frozen training/evaluation pack pairs, and measure their response to an infinitesimal common log-output-scale direction alongside the actual-step loss changes. This is an objective-response observation, not another trained trajectory or a quality-selected rescaling.

Opposed radial responses would identify a concrete scale tension in the registered objective. Little radial opposition despite the local cost would put more weight on nonuniform parameter interactions and optimizer/sampling effects. Neither outcome would prove long-run mediation. The missing exact finite loss change on the gradient's own training pack also limits interpretation of the negative-dot/positive-evaluation-loss discrepancy. These are proposals only; no new diagnostic or fit is admitted here.

What should be resisted is the leap from “this cross policy spends local objective progress” to “cross-owner relationships cannot help a persistent map.” The present result concerns one weighting, event law, architecture and set of native states on two fixed representations. It supports revisiting how relational objectives are expressed before adding more work, while preserving the unresolved learned-multiscale and unseen-placement questions.

The probe and its summaries/figure cost **96.028363 GPU-stage seconds and 96.961659 CPU seconds** across five completed task receipts. Registration, admission and analysis are separately attributed. The diagnostic accessed only the existing 2M training support and graph; inherited trunk/PCA/encoder exposure remains as registered (MONET has an 8M known PCA/trunk support union, with upstream encoder exposure unknown). The independent evaluation packs are fresh *training-law* samples, not held-out points.

[Analysis and exact evidence bindings](../reviews/S7B-outcomes-analysis-v1.json) · [Readable analysis/advice](../reviews/S7B-outcomes-analysis-v1.md)

Manager adoption: the complete paired means, sign counts and all-policy clipping observations were independently recomputed from every saved per-pack record. This adoption is separate from the analyst’s authorship. [Adoption evidence](../reviews/S7B-manager-adoption-v1.json).
