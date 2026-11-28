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

All active coordinates stayed bit-identical, and the surrounding-map retention screens passed. But the repair also made the mixed inference benchmark about 24% slower, exceeding its 10% allowance. **Neither repair qualifies.** We are now separating magnitude and direction effects on CPU to understand what the small offsets preserve. These targeted results concern exact activation collapse, not the prevalence or removal of visible bands.

The [research receipt](https://github.com/enjalot/latent-labs/blob/main/logs/process/2026-09-13_card054-and-card057-results.md) records the criteria, timings and independent audit.

## A clue in the direction of the offset

The CPU decomposition gave a more specific lead. Keeping each point's original offset magnitude along a single common ray nearly reproduced the repair's gain. Yet setting every magnitude to the same reference-derived value, while preserving the learned directions, did even better: B15 reached **33.92% for ordinary 2M and 34.01% for half-strength 4M**. Isotropic random directions at the same constant radius reached only 10.89% and 15.56%.

There is useful neighbor-ordering information in both the magnitude and direction before the final activation. Their interaction matters: randomizing magnitudes largely destroyed the gain, while equalizing magnitudes revealed finer directional distinctions. These are results on the same exposed queries, not fresh confirmation. A normalized-direction repair still needs checks on new queries, the surrounding map and inference speed. The [decomposition receipt](https://github.com/enjalot/latent-labs/blob/main/logs/process/2026-09-13_card059-collapse-decomposition.md) includes every control and its limitations.
