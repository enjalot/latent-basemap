# Can parent-group translations remove the remaining seams?

[Design](parent-group-offsets-plan.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-parent-group-offsets-v1.json) · [Corrected boundary evidence](cross-parent-seams.md) · [Synthesis](window-synthesis.md)

H34 moves each native 3D parent and all four of its children by the same fixed translation. One training-only control minimizes disagreement between parents; the other minimizes disagreement between children across parent boundaries. Both use an exact zero-mean solution, with no tunable penalty. The baseline is H29’s frozen rigid frame.

These translations preserve every within-parent and child-to-parent vector. They can change cross-parent agreement and placement relative to the fixed overview. Raw chart coordinates, routing and owner-window lookup remain the same; this is a display-frame intervention, not learned sharing across scales.

Full bounds: 0.344 GPU-stage hours, 2.000 CPU-core hours and 0.027 GiB. [Actual charges](resource-accounting.md).

![Cross-parent seams and overview agreement](figures/parent-group-offsets-v2.svg)

## OpenAlex

| Fitting target | Training MSE before | After | Within-edge variance | Cycle residual |
|---|---:|---:|---:|---:|
| fine | 0.3300 | 0.0244 | 0.0089 | 0.0155 |
| parent | 0.3342 | 0.0343 | 0.0228 | 0.0115 |

[Training fit and complete offsets](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/parent-group-offsets-v1/fit.json). Squared units are overview RMS². The residual decomposes into variation within a face and inconsistency around graph cycles. This bounds only constant group translations, with equal face weights; it is not a limit on rotations or jointly learned geometry.

### within parent

Eligible queries: 1024/1024. All distances use the unchanged overview RMS.

| Fit target | Fine seam | Parent seam | Owner/overview | Owner movement | Change in fine seam [95% CI] |
|---|---:|---:|---:|---:|---|
| baseline | 0.1138 | 0.0000 | 0.2209 | 0.0000 | +0.0000 [+0.0000, +0.0000] |
| parent | 0.1138 | 0.0000 | 0.6965 | 0.7087 | -0.0000 [-0.0000, +0.0000] |
| fine | 0.1138 | 0.0000 | 0.7063 | 0.7189 | -0.0000 [-0.0000, +0.0000] |

Within-parent differences at about 10⁻¹⁹ are floating-point roundoff. The preserved geometry is checked directly; it is not an estimated improvement.

### cross parent

Eligible queries: 1005/1024. All distances use the unchanged overview RMS.

| Fit target | Fine seam | Parent seam | Owner/overview | Owner movement | Change in fine seam [95% CI] |
|---|---:|---:|---:|---:|---|
| baseline | 0.5205 | 0.5416 | 0.2149 | 0.0000 | +0.0000 [+0.0000, +0.0000] |
| parent | 0.1401 | 0.1756 | 0.6798 | 0.7017 | -0.3804 [-0.3901, -0.3709] |
| fine | 0.1376 | 0.1794 | 0.6896 | 0.7120 | -0.3828 [-0.3927, -0.3737] |

[Full paired/absolute intervals, tails, face-distance cohorts, parent groups and preservation checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/parent-group-offsets-v1/seams.json). Query coordinates and corrected family identities replay the H30 baseline exactly.

## MONET

| Fitting target | Training MSE before | After | Within-edge variance | Cycle residual |
|---|---:|---:|---:|---:|
| fine | 0.3742 | 0.0081 | 0.0047 | 0.0034 |
| parent | 0.3704 | 0.0128 | 0.0093 | 0.0035 |

[Training fit and complete offsets](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/parent-group-offsets-v1/fit.json). Squared units are overview RMS². The residual decomposes into variation within a face and inconsistency around graph cycles. This bounds only constant group translations, with equal face weights; it is not a limit on rotations or jointly learned geometry.

### within parent

Eligible queries: 1024/1024. All distances use the unchanged overview RMS.

| Fit target | Fine seam | Parent seam | Owner/overview | Owner movement | Change in fine seam [95% CI] |
|---|---:|---:|---:|---:|---|
| baseline | 0.0832 | 0.0000 | 0.2845 | 0.0000 | +0.0000 [+0.0000, +0.0000] |
| parent | 0.0832 | 0.0000 | 0.7453 | 0.7436 | -0.0000 [-0.0000, +0.0000] |
| fine | 0.0832 | 0.0000 | 0.7555 | 0.7543 | -0.0000 [-0.0000, +0.0000] |

Within-parent differences at about 10⁻¹⁹ are floating-point roundoff. The preserved geometry is checked directly; it is not an estimated improvement.

### cross parent

Eligible queries: 965/1024. All distances use the unchanged overview RMS.

| Fit target | Fine seam | Parent seam | Owner/overview | Owner movement | Change in fine seam [95% CI] |
|---|---:|---:|---:|---:|---|
| baseline | 0.5639 | 0.5730 | 0.2772 | 0.0000 | +0.0000 [+0.0000, +0.0000] |
| parent | 0.0857 | 0.1101 | 0.6974 | 0.7165 | -0.4783 [-0.4873, -0.4692] |
| fine | 0.0827 | 0.1094 | 0.7072 | 0.7268 | -0.4813 [-0.4905, -0.4722] |

[Full paired/absolute intervals, tails, face-distance cohorts, parent groups and preservation checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/parent-group-offsets-v1/seams.json). Query coordinates and corrected family identities replay the H30 baseline exactly.

Training correspondence roles are disjoint from the exposed evaluation families. Equal face weights in fitting differ from query weights in evaluation. Conditional family intervals do not measure fit variation. No continuous-seam, natural-navigation, mixed-chart retrieval or promotion claim is made. The full [H24 quality, coverage, density and insertion costs](finer-support.md) remain applicable to the unchanged raw lookup.
