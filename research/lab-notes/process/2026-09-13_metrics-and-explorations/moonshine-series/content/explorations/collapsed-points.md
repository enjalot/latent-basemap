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

A small repair already improved fine neighbor ordering in a separately selected collapse cohort. Its FP32 implementation passed; an FP16 version did not retain the fine ordering. That result does not establish that visible bands are removed. We are preparing an inference repair limited to collapsed outputs, with explicit checks for the effect on the surrounding map.
