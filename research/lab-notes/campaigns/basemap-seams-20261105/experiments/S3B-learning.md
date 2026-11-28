# Why do large hard-crossing tails remain?

**S3B is complete on both sources; independent result-claims review passed.** Agreement lowered typical hard-routing jumps, but MONET's large-tail improvement was much weaker. Before another fit, we will determine whether those tail paths are concentrated in chart pairs with little direct overlap exposure.

The diagnostic keeps both sources, all64 original synthetic calibration paths, both dimensions, five hard-map families and all120 possible owner pairs. It relates the observed pair-specific gaps to training seam membership and expected sampler draws, with zero-path groups explicit. It also describes the saved chart-wide penalty-gradient norms through training. Those norms cannot be assigned to individual chart pairs, and expected draws are not actual unique coverage or effective learning.

This describes whether large gaps occur in sparse or larger broad-membership contexts; it cannot establish exposure adequacy, locate the causal bottleneck or measure source-local support near off-manifold crossings. Application utility remains in the completeS2 retrieval andS3 motion profiles. There is no promotion, continuity or new advancement gate. The bound is180CPU seconds, zeroGPU, within the unchanged tranche envelope.

[Registration](../registrations/S3B-v1.json) · [Interpretation clarification](../registrations/S3B-interpretation-v1.json) · [Prospective scientific review](../reviews/S3B-design-review-v1.md).

## Large jumps occur across contrasting exposure contexts

The64 paths cross22 distinct owner pairs on OpenAlex and18 onMONET. Every observed pair has at least one training seam row. The complete artifact retains all120 possible pairs, including those not crossed; this is not a claim that all120 are geometrically adjacent. The zero-training-seam charts (OpenAlex3/MONET5) do not appear in these selected crossings.

The table gives selected contrasting examples, with the **largest observed3D gap per pair**, normalized by rootRMS. These are descriptive examples from the complete roster, not independently selected test groups.

| Source / owner pair | Observed paths | Unique training seam rows | Expected draws, two directions | O gap | OC gap | OCA gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MONET0–8 | 1 | 1 | 193 /26 | .710 | .751 | .715 |
| MONET7–10 | 1 | 2,999 | 149,207 /52,098 | .760 | .829 | .730 |
| MONET1–2 | 6 | 27,530 | 733,138 /275,401 | .742 | .510 | .511 |
| MONET7–11 | 11 | 16,257 | 808,820 /617,500 | .683 | .643 | .689 |
| OpenAlex13–15 | 1 | 619 | 27,036 /165,284 | .858 | .872 | .857 |
| OpenAlex8–10 | 3 | 4,626 | 133,368 /81,906 | .587 | .371 | .309 |

MONET's one-point pair supports a concrete sparse-exposure concern. But its largestOC jump occurs in a pair with2,999 distinct seam rows, and large residual gaps remain in pairs with16,257 or27,530 rows. Large gaps occur in both very sparse and much larger broad pair-membership contexts; these counts alone do not locate the remaining bottleneck. Substantial membership and many expected draws do not establish local support near a particular crossing, unique realized coverage, or effective learning. OpenAlex's largest remaining gap likewise survives in a less populated pair, without proving that619 rows were sufficient or insufficient.

## The saved gradients do not show a uniformly dominant penalty

At the final4096-update checkpoint, median coefficient-weighted gradient norm divided by fuzzy-loss gradient norm across all16 charts is:

| Source | 2D OC agreement | 3D OC agreement | 3D OCA agreement | 3D OCA anchor |
| --- | ---: | ---: | ---: | ---: |
| OpenAlex | .0497 | .0477 | .0343 | .0514 |
| MONET | .0725 | .0429 | .0299 | .0454 |

These are pre-clipping L2 norms from one saved sampled pack per chart andcheckpoint, including the chart with zero seam gradient. The complete record includes1024/2048/3072/4096, both dimensions andall four arms. For3D OC, the median agreement ratio was.0636 OpenAlex/.0641 MONET at1024; it is lower at4096. Initial calibration used a different RMS aggregation, so these medians are not a matched estimate of change from the initial25% calibration target. Counterfactual penalty norms inC/O, and the inactive anchor norm inOC, are labeled and are not training influence.

A small instantaneous norm cannot establish a weak accumulated effect, and these chart-wide gradients cannot be assigned to individual owner pairs. Direction, cancellation, clipping andAdam preconditioning remain unmeasured. The observation argues against assuming that the initial calibration fixes the penalty's relative strength through training; it does not automatically justify a stronger coefficient.

**What changed:** remaining tails have heterogeneous exposure contexts. The aggregate counts do not locate the bottleneck, and another global smoothness sweep would not distinguish the causes. **Certainty:** exact descriptive accounting of the saved roster; no path bootstrap, causal inference or natural-arrival frequency. **Unanswered:** local source support near each synthetic crossing, off-manifold extrapolation, optimization balance and head capacity. A source-local support comparison would test whether broad counts hide poor support near a crossing. A targeted exposure intervention at matched work could test one exposure hypothesis; a poor result would still leave optimization, extrapolation and residual incompatibility unresolved. Any such intervention must preserveS2 quality and the independent local-ordering investigation.

Implementation validity passed for the full saved roster. Mechanism evidence is associational; application utility remains inS2/S3 and promotion is unassessed. The diagnostic cost **2.807529 CPU seconds, zeroGPU**; the prospective review cost is accounted separately once.

[Complete pair/gradient record](/data2/latent-basemap-research/seams-20261105/crossings/tail-context/result.json) · [Execution receipt](/data2/latent-basemap-research/seams-20261105/jobs/s3b-tail-context-v1/receipt.json).

[Independent claims review](../reviews/S3B-claims-review-v1.md) confirmed the numerical record and narrowed the exposure interpretation; no causal sufficiency claim is made.
