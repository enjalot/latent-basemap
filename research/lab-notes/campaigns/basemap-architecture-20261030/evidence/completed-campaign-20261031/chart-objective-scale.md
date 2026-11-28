# Why did the direct ordering recipe contract the maps?

[Prospective diagnostic](chart-objective-scale-plan.md) · [Original objective experiment](chart-neighbor-objective.md) · [Scientific synthesis](window-synthesis.md)

This is an explicitly post-exposure diagnosis of H41. It tests the loss scale and a uniform-scaling control without changing any trained model or original gate. A constant output has pair BCE equal to log2 regardless of the teacher probabilities. Its coordinate MSE is computed at the training-teacher centroid in each parent.

A positive uniform scale within a parent preserves Euclidean neighbor ordering. Consequently, contraction by itself cannot explain the observed source-quality loss. The matched-scaling control below distinguishes a change in overall size from additional coordinate distortion.

## OpenAlex

| Full training bank, equal mean over parents | Coordinate MSE | Pair BCE | MSE +0.01×BCE |
|---|---:|---:|---:|
| H25 | 0.025728 | 4239.771805 | 42.423446 |
| H41 | 0.364184 | 13.945099 | 0.503635 |
| Best constant per parent | 1.000217 | 0.693147 | 1.007148 |

The constant beats H25 under this diagnostic objective in **16/16 parents**. The aggregate coefficient where they tie is **0.00022988213**, versus the tested0.01. The teacher-probability entropy lower bound is **0.451374**; this is a mathematical lower bound, not proof the function class can attain it.

H25 orders the selected positive before the negative in **53.108%** of pairs; H41 does so in **57.221%**. This modest ordering change accompanies the much larger BCE change. Parent results and ties remain in the linked evidence.

Across the16 parents, candidate reference RMS radius is **0.380–0.706× H25**. [Per-parent spread, collisions and all training readouts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-objective-scale-v1/diagnostic.json).

| Fixed query coordinate MSE | Mean |
|---|---:|
| H25 | 0.067859 |
| H41 | 0.370413 |
| H25 uniformly scaled to H41 reference RMS | 0.244996 |

H41 minus the matched uniform-scaling control: **0.125416 [0.093449, 0.161986]** MSE, conditional95% family interval. The analytical uniform control keeps H25 neighbor ordering; it is not a new projected float32 map or a promoted placement method.

## MONET

| Full training bank, equal mean over parents | Coordinate MSE | Pair BCE | MSE +0.01×BCE |
|---|---:|---:|---:|
| H25 | 0.020775 | 199834.516250 | 1998.365938 |
| H41 | 0.885760 | 3.591389 | 0.921674 |
| Best constant per parent | 1.000931 | 0.693147 | 1.007863 |

The constant beats H25 under this diagnostic objective in **16/16 parents**. The aggregate coefficient where they tie is **4.9048557e-06**, versus the tested0.01. The teacher-probability entropy lower bound is **0.368803**; this is a mathematical lower bound, not proof the function class can attain it.

H25 orders the selected positive before the negative in **53.281%** of pairs; H41 does so in **57.905%**. This modest ordering change accompanies the much larger BCE change. Parent results and ties remain in the linked evidence.

Across the16 parents, candidate reference RMS radius is **0.028–0.384× H25**. [Per-parent spread, collisions and all training readouts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-objective-scale-v1/diagnostic.json).

| Fixed query coordinate MSE | Mean |
|---|---:|
| H25 | 0.053971 |
| H41 | 0.877948 |
| H25 uniformly scaled to H41 reference RMS | 0.666216 |

H41 minus the matched uniform-scaling control: **0.211732 [0.189565, 0.233511]** MSE, conditional95% family interval. The analytical uniform control keeps H25 neighbor ordering; it is not a new projected float32 map or a promoted placement method.

**Validity:** exact existing training/query roles and qualified constant/entropy/crossover/scale algebra. **Mechanism:** the loss strongly rewards avoiding large local-order logits; output contraction accompanies additional geometric distortion. This identifies an incentive, not a unique optimizer trajectory. **Utility:** the original H41 quality result remains negative under its unchanged gates. **Promotion:** not assessed.

The full-bank diagnostic uses float64 public coordinates and stored float32 teacher probabilities; it is not exactly the optimized float32 minibatch objective. The RMS-matched control is exploratory and matched to an exposed result. No fresh confirmation, fit replication, coefficient adjustment or new GPU work occurred in H42.
