---
title: "When different embeddings share an exact coordinate"
description: "A final activation can erase variation, including variation among points used in training."
series: "Research explorations"
order: 4
tags: [research, explorations]
---

In one audited pile, 88 distinct embeddings reached the same map coordinate because every unit in the final ReLU layer was inactive. The output was the last layer's bias. CPU calculations in both FP32 and FP64 reproduced the collapse.

We then counted this exact condition across all 103.8M rows for four new 3D heads. Ordinary 2M had 44,416 affected points, half-strength 2M had 145, ordinary 4M had four, and half-strength 4M had 22,477. These are activation-collapse counts, not counts of bands.

:::figure{id=exploration-collapse-contacts}
### Inspecting fixed samples from the full-corpus collapse census
The thumbnails come from local cached corpus data. Every displayed row was fixed as part of the forward audit before we inspected its image. Open the sheet to inspect it at full size.
:::

The ordinary 2M sample contains many domes and lattice-like structures. The half-strength 4M sample contains many signs, lettering, and calligraphy images. These descriptions come from the displayed samples and are not semantic labels for every affected point.

Almost every affected row has a distinct raw encoder vector. The ordinary 2M pile includes 967 training points; the half-strength 4M pile includes 1,028. Exact collapse therefore also occurs on training inputs. A full-corpus activation check is a useful addition to pipeline validation even when aggregate recall looks acceptable.

A small repair already improved fine neighbor ordering in a separately selected collapse cohort. Its FP32 implementation passed; an FP16 version did not retain the fine ordering. We then tested a repair limited to collapsed outputs, with explicit checks for the surrounding map and inference cost.

## Separating the pile is not the whole test

For this test, we selected 512 nontraining collapsed points per head and excluded earlier diagnostic panels and reviewed census samples. We measured recovery of each point's 15 nearest encoder neighbors from a 250K reference. Here **B15** means inspecting only the 15 closest map points. Exact ties are scored by their expected recovery, so an arbitrary ordering inside the original pile cannot determine the result.

| Head | Original pile | Confined repair | Shuffled-direction control |
|---|---:|---:|---:|
| Ordinary 2M | 10.49% | 24.54% | 23.93% |
| Half-strength 4M | 15.86% | 26.59% | 26.50% |

The repair separated each pile into 512 distinct FP32 coordinates. The control did too. That control keeps each point's learned offset magnitude but exchanges directions between points, separately within the reference and query populations. It therefore retains information from the model; its success is not evidence that arbitrary jitter would work equally well.

The repair gained only 0.61 percentage points over that control for ordinary 2M, and 0.09 for half-strength 4M. Both miss our one-percentage-point requirement; the paired 98.75% intervals are [0.31, 0.92] and [−0.07, 0.25] percentage points. Recovery at the larger inspection budgets B250 and B2000 was unchanged on these selected queries.

All active coordinates stayed bit-identical, and the surrounding-map retention screens passed. But the repair also made the mixed inference benchmark about 24% slower, exceeding its 10% allowance. **Neither original repair qualified.** We then separated magnitude and direction effects on CPU to understand what the small offsets preserve. These targeted results concern exact activation collapse, not the prevalence or removal of visible bands.

The [research receipt](https://github.com/enjalot/latent-labs/blob/main/logs/process/2026-09-13_card054-and-card057-results.md) records the criteria, timings and independent audit.

## A clue in the direction of the offset

The CPU decomposition gave a more specific lead. Keeping each point's original offset magnitude along a single common ray nearly reproduced the repair's gain. Yet setting every magnitude to the same reference-derived value, while preserving the learned directions, did even better: B15 reached **33.92% for ordinary 2M and 34.01% for half-strength 4M**. Isotropic random directions at the same constant radius reached only 10.89% and 15.56%.

There is useful neighbor-ordering information in both the magnitude and direction before the final activation. Their interaction matters: randomizing magnitudes largely destroyed the gain, while equalizing magnitudes revealed finer directional distinctions. Those results used the same exposed queries. They motivated a separate test of normalized directions on new queries, with checks on the surrounding map and inference speed. The [decomposition receipt](https://github.com/enjalot/latent-labs/blob/main/logs/process/2026-09-13_card059-collapse-decomposition.md) includes every control and its limitations.

## Confirmation on new queries

We then selected 1,024 additional collapsed points per head and a new 900-point general guard. The new queries exclude the earlier repair panels and recorded training/evaluation supports. The reference remains fixed at 250K points. These queries are fresh to the repair experiments, rather than a random sample of all corpus points.

| Head | Original pile B15 | Earlier repair | Normalized-direction repair |
|---|---:|---:|---:|
| Ordinary 2M | 10.69% | 23.99% | **34.09%** |
| Half-strength 4M | 15.76% | 26.27% | **35.66%** |

Both repairs passed. The gain over the earlier repair was 10.10 percentage points for ordinary 2M and 9.39 for half-strength 4M. The paired intervals were [8.62, 11.58] and [8.06, 10.75] percentage points, with confidence levels adjusted for the six primary comparisons. Random-direction controls again stayed near the original pile. B250 and B2000 were unchanged on the new targeted and general panels, and the source, sparse-region and neighborhood-quality screens passed.

A conservative CPU prefilter also reduced the mixed inference overhead to about **4%**, while producing the same repair coordinates. It skips a GPU activity check when none of the teacher outputs equals the final-layer bias. A bias match still requires checking the hidden activation; equality alone does not prove collapse. Every active coordinate remains bit-identical.

This confirms a repair benefit on the fixed 250K reference. It does not certify the underlying map or show that broader visual bands are gone. The full-corpus test below limits how far this result carries. The [confirmation receipt](https://github.com/enjalot/latent-labs/blob/main/logs/process/2026-09-13_card060-and-card063-results.md) includes the failed first speed test, corrected canary, fixed criteria and independent audit.


## What changes at full-corpus scale

We applied the same fixed repair to every point meeting the exact-collapse condition: 44,416 points in ordinary 2M and 22,477 in half-strength 4M. An independent audit checked every changed row against the formula and verified that all other coordinates remained bit-identical. This establishes that the patch was applied correctly; it does not establish neighborhood quality.

We then recomputed encoder neighbors and map retrieval against **103,813,802 reference points**, excluding the union of all 2,948 query IDs. The queries are the same targeted and general panels used in the preceding confirmation. This is a new reference-scale test, not another fresh-query replication. Each reference tier needs its own encoder truth; reusing the 250K neighbors would answer a different question.

| Head | Original B15 | Repaired B15 | Gain, percentage points |
|---|---:|---:|---:|
| Ordinary 2M | 0.03% | 0.64% | +0.61 |
| Half-strength 4M | 0.05% | 0.93% | +0.88 |

The gains remain positive: paired 97.5% intervals are **[0.45, 0.78]** and **[0.69, 1.07]** percentage points. Both are below the prospective three-point requirement. All old-map retention, source, sparse-region and movement guards passed. **Neither repair qualifies under the full-reference screen.** The earlier small-reference result is preserved, and we have not relaxed either experiment's criteria.

An inspection budget of 15 now competes with a much denser map and a newly computed set of encoder neighbors. The large small-reference improvement therefore does not carry over in absolute size. This does not mean the repair has no benefit; it means that separating an exact pile and preserving surrounding coordinates are insufficient evidence for useful fine-neighbor recovery at full-corpus scale.

The encoder-truth audit independently reconstructed every retained candidate and repeated exhaustive CPU reference scans for three predeclared queries. The map-side audit independently checked fixed full-reference distance/tie probes and the reported comparisons. Neither audit is a second exhaustive computation for every query. The [full-reference research receipt](https://github.com/enjalot/latent-labs/blob/main/logs/process/2026-09-13_card065-card066-closeout.md) records those limits. The public default map remains unchanged.
