# Fine-chart frames aligned with their 3D parents

[Design](parent-frames-plan.md) · [Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-parent-frames-v1.json) · [Existing chart quality](finer-support.md) · [Synthesis](window-synthesis.md)

H29 changes the display frames of existing fine3D charts. The baseline aligns them with the flat overview. Two new controls align them with their actual3D parent: proper rotation and translation at fixed scale, or the same transform with a positive uniform scale. Both preserve each chart’s shape; the rigid arm also preserves its absolute internal distances. Reflections are disallowed.

Raw local lookup coordinates, overview, ownership, insertion and candidate visibility remain exact. Retrieval continues to use those original raw coordinates, so its H24 quality profile is inherited. This study makes no claim about ranking a union of several charts in the transformed display frame. Only the original65k training correspondences fit the new frames.

Full bounds: 1.125 CPU-core hours, zero GPU-stage hours, 0.021 GiB. CPU frame-parameter workers honor the earlier fit cutoff.

![Parent alignment reduces local discrepancies while increasing distance from the overview](figures/parent-frames.svg)

## OpenAlex

All distances below are normalized by the same fixed overview RMS.

| Display frame | Parent/child | Overview/child | Fine sibling | Version movement |
|---|---:|---:|---:|---:|
| Existing overview frame | 0.2200 | 0.1189 | 0.2896 | 0.0000 |
| rigid | 0.0983 | 0.2209 | 0.1170 | 0.1901 |
| similarity | 0.0899 | 0.2199 | 0.1107 | 0.1910 |

| Change from existing frame | Parent/child [95% CI] | Overview/child | Fine sibling | Version movement |
|---|---|---|---|---|
| rigid | -0.1217 [-0.1285, -0.1153] | +0.1019 [+0.0943, +0.1098] | -0.1726 [-0.1803, -0.1648] | +0.1901 [+0.1825, +0.1981] |
| similarity | -0.1301 [-0.1373, -0.1235] | +0.1010 [+0.0934, +0.1088] | -0.1789 [-0.1869, -0.1705] | +0.1910 [+0.1837, +0.1986] |

[Full absolute and paired intervals, tails, original boundary cohorts, training/support diagnostics and transform records](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/parent-frames-v1/frames.json).

rigid: frame fitting 0.0129s; transform parameters 6,656 bytes. Scale min/p10/median/p90/max: 1.000, 1.000, 1.000, 1.000, 1.000. Frame application singleton/batch1024 ordered medians: 6.63/32.61μs. These omit source access and chart insertion.

similarity: frame fitting 0.0133s; transform parameters 6,656 bytes. Scale min/p10/median/p90/max: 0.352, 0.526, 1.271, 2.459, 5.151. Frame application singleton/batch1024 ordered medians: 6.23/32.65μs. These omit source access and chart insertion.

## MONET

All distances below are normalized by the same fixed overview RMS.

| Display frame | Parent/child | Overview/child | Fine sibling | Version movement |
|---|---:|---:|---:|---:|
| Existing overview frame | 0.2677 | 0.1378 | 0.3280 | 0.0000 |
| rigid | 0.0750 | 0.2845 | 0.0832 | 0.2559 |
| similarity | 0.0656 | 0.2817 | 0.0518 | 0.2531 |

| Change from existing frame | Parent/child [95% CI] | Overview/child | Fine sibling | Version movement |
|---|---|---|---|---|
| rigid | -0.1927 [-0.2005, -0.1844] | +0.1467 [+0.1374, +0.1558] | -0.2449 [-0.2538, -0.2360] | +0.2559 [+0.2476, +0.2641] |
| similarity | -0.2021 [-0.2102, -0.1939] | +0.1439 [+0.1346, +0.1530] | -0.2762 [-0.2861, -0.2661] | +0.2531 [+0.2450, +0.2611] |

[Full absolute and paired intervals, tails, original boundary cohorts, training/support diagnostics and transform records](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/parent-frames-v1/frames.json).

rigid: frame fitting 0.0127s; transform parameters 6,656 bytes. Scale min/p10/median/p90/max: 1.000, 1.000, 1.000, 1.000, 1.000. Frame application singleton/batch1024 ordered medians: 6.07/31.86μs. These omit source access and chart insertion.

similarity: frame fitting 0.0132s; transform parameters 6,656 bytes. Scale min/p10/median/p90/max: 0.085, 0.230, 0.481, 0.961, 2.242. Frame application singleton/batch1024 ordered medians: 5.70/31.91μs. These omit source access and chart insertion.

Validity is checked separately from utility: frame algebra and unchanged raw retrieval do not establish a perceptually smooth interface. No new perceptual acceptance threshold or promotion was registered. All paired intervals condition on the fixed native charts and1,024 exposed families.

Sibling comparisons use the original32fine sibling pairs within coarse parents. They do not cover every adjacency or cross-parent seam. Version movement is a change between display configurations, not movement of old points as arrivals are inserted. These are sampled same-point comparisons, not continuous path bounds.

Posthoc alignment does not share learned parameters between scales. Training-correspondence error, other native-fitted support and unseen-query movement remain separate. Existing quality, density and coverage profiles stay available in [H24](finer-support.md); whole source-to-coordinate costs remain there as well.
