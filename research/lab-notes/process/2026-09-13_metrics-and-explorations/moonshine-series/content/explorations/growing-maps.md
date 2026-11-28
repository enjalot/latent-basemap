---
title: "Keeping a map useful as new data arrives"
description: "Position stability and neighborhood stability can disagree when the reference population changes."
series: "Research explorations"
order: 5
tags: [research, explorations]
---

When a map changes, a point can move together with its neighbors or move relative to them. It can also stay still while arriving points change which neighbors a reader encounters.

The figure follows a query and 15 fixed encoder neighbors through the earlier image and language updates. Its population controls separate old-point movement from arriving-point movement. Interpolated positions help inspect the paths; the reported recall values belong to the endpoints.

:::figure{id=exploration-neighbor-motion}
### Following identities through an update
Choose an image or language example and move the interpolation slider. These are the earlier frozen/anchored comparisons, not the later bounded policy described below. Qualitative text readings inherit the stored-text formatting limitations.
:::

## A bounded update policy

We tested a simple rule: existing points move toward the updated map by at most 4.9% of the original map's RMS radius; arriving points use the updated map directly. References and queries follow the same rule.

On 13,600 fresh image queries, the policy passed its combined guards. Arriving-image B250 improved by 0.00935 versus the frozen model, with a 95% interval of [0.00604, 0.01269]. Old confirmation-point p99 movement was 0.049 times the original radius, while the source-retention guards passed.

The analogous Jina test failed. Chinese B250 improved by 0.15661, but Vietnamese B2000 dropped by 0.01711 and Chinese-to-other-language recovery remained 0.3026 versus the frozen map's 0.3745. Capping movement did not fix the neighborhood changes.

These tests route by source or language as a proxy for arrival. A deployed system needs actual map-membership metadata: exclusion from model training does not make a point new to an existing map. The image test uses a fresh query set within the same reference/source family; the language test reuses exposed evaluation queries.
