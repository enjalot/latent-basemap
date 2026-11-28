# Persistent2D/3D maps: evolving research report

Updated 2026-10-30T10:20:53.482348+00:00.

[Paired quality changes](figures/primary-contrasts.svg) · [2D/3D population and resolution](figures/density-range.svg)

## Does native 3D extend a persistent map?

| Space / successful updates | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| monet / 323,102 | +3.574 [+3.237, +3.927] | +6.556 [+5.879, +7.235] | +1.379 [+0.837, +1.948] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/monet-A4000000-w1024-d3-s42-u323102.json) |
| monet / 650,874 | +3.237 [+2.871, +3.615] | +4.888 [+4.266, +5.496] | +0.973 [+0.482, +1.437] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/monet-A4000000-w1024-d3-s42-u650874.json) |
| openalex / 323,102 | +2.380 [+2.160, +2.593] | +9.627 [+9.038, +10.221] | +4.652 [+4.089, +5.221] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/openalex-A4000000-w1024-d3-s42-u323102.json) |
| openalex / 650,874 | +2.075 [+1.851, +2.318] | +6.727 [+6.149, +7.285] | +1.659 [+1.094, +2.210] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/openalex-A4000000-w1024-d3-s42-u650874.json) |

monet at 323,102: The tight-neighborhood improvement exceeds the unchanged0.5 percentage-point useful margin on these fixed development queries. Review all tails, regions and costs before choosing a follow-up.
monet at 650,874: The tight-neighborhood improvement exceeds the unchanged0.5 percentage-point useful margin on these fixed development queries. Review all tails, regions and costs before choosing a follow-up.
openalex at 323,102: The tight-neighborhood improvement exceeds the unchanged0.5 percentage-point useful margin on these fixed development queries. Review all tails, regions and costs before choosing a follow-up.
openalex at 650,874: The tight-neighborhood improvement exceeds the unchanged0.5 percentage-point useful margin on these fixed development queries. Review all tails, regions and costs before choosing a follow-up.

## Can training selection improve unseen coverage?

| Space / successful updates | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| monet / 323,102 | -0.734 [-1.089, -0.400] | -3.815 [-4.699, -2.944] | -1.606 [-2.293, -0.947] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/monet-coverage1000000-w1024-d2-s42-u323102.json) |
| monet / 650,874 | -1.255 [-1.605, -0.905] | -4.351 [-5.181, -3.512] | -1.597 [-2.277, -0.874] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/monet-coverage1000000-w1024-d2-s42-u650874.json) |
| openalex / 323,102 | +0.148 [-0.005, +0.314] | +0.065 [-0.514, +0.649] | -0.409 [-1.104, +0.275] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/openalex-coverage1000000-w1024-d2-s42-u323102.json) |
| openalex / 650,874 | +0.197 [+0.023, +0.378] | +0.322 [-0.259, +0.908] | -1.048 [-1.701, -0.394] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/openalex-coverage1000000-w1024-d2-s42-u650874.json) |

monet at 323,102: Tight-neighborhood recovery decreases; the broader profile determines whether there is a useful tradeoff. Broader B2000 recovery decreases by more than0.5 percentage points. The zero-B15 fraction increases by more than1 percentage point.
monet at 650,874: The intervention harms tight-neighborhood recovery beyond the unchanged useful-effect magnitude in this tested setting. Broader B2000 recovery decreases by more than0.5 percentage points. The zero-B15 fraction increases by more than1 percentage point.
openalex at 323,102: The conditional interval includes no tight-neighborhood change; this comparison remains unresolved at that scale. Review all tails, regions and costs before choosing a follow-up.
openalex at 650,874: Tight-neighborhood recovery improves, with remaining uncertainty about the registered useful magnitude. Broader B2000 recovery decreases by more than0.5 percentage points.

[Regional exposure diagnostic](coverage-exposure.md). Optimized support is1M, chosen using source-region metadata from a reserved4M training pool and inherited16384 calibration-center inputs. This is not an information-matched1M comparison. Fitted-family diagnostics are not all selected training points.

## Does the negative window change the support story?

| Space / successful updates | B15 change, pp [95% CI] | B250 | B2000 | Evidence |
|---|---|---|---|---|
| monet / 323,102 | -0.487 [-0.788, -0.173] | -1.825 [-2.590, -1.086] | +0.462 [-0.098, +1.037] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/monet-A1000000-w1024-d2-s42-window500k-u323102.json) |
| openalex / 323,102 | -0.161 [-0.317, +0.003] | -1.366 [-1.934, -0.812] | -0.138 [-0.824, +0.490] | [Full profile and regional changes](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/contrasts/openalex-A1000000-w1024-d2-s42-window500k-u323102.json) |

monet at 323,102: Tight-neighborhood recovery decreases; the broader profile determines whether there is a useful tradeoff. The zero-B15 fraction increases by more than1 percentage point.
openalex at 323,102: The conditional interval includes no tight-neighborhood change; this comparison remains unresolved at that scale. Review all tails, regions and costs before choosing a follow-up.

Both maps stop at323102 updates on the unchanged650874-update cosine schedule. This tests sampler sensitivity, not full-horizon convergence or the original medium2M/4M U3 experiment.

## How much detail survives population growth?

[Existing 2D population and resolution table](operating-range.md).

The same frozen3D coordinates are scored against increasing clean and serving reference tiers. Current nearest-neighbor targets and original1M targets remain separate. CPU density arithmetic is distinct from the primary CUDA path.

| Space / population | References | B250 recovery, 2D → 3D | B250 change, pp [95% CI] | Original1M-target B250 change | Zero B15, 2D → 3D | Evidence |
|---|---|---|---|---|---|---|
| monet / clean | 1,000,000 | 59.062% → 63.307% | +4.245 [+3.073, +5.404] | +4.245 [+3.073, +5.404] | 44.141% → 33.691% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-monet-A4000000-w1024-d3-s42-clean-r1000000.json) |
| monet / clean | 16,000,000 | 15.189% → 21.159% | +5.970 [+4.811, +7.103] | +3.151 [+2.363, +3.965] | 86.621% → 75.000% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-monet-A4000000-w1024-d3-s42-clean-r16000000.json) |
| monet / clean | 4,000,000 | 34.473% → 40.098% | +5.625 [+4.421, +6.882] | +5.169 [+4.010, +6.263] | 67.480% → 56.934% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-monet-A4000000-w1024-d3-s42-clean-r4000000.json) |
| monet / clean | 69,722,800 | 5.833% → 9.681% | +3.848 [+3.060, +4.629] | +1.146 [+0.736, +1.549] | 94.336% → 86.719% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-monet-A4000000-w1024-d3-s42-clean-r69722800.json) |
| monet / serving | 1,000,000 | 59.466% → 63.971% | +4.505 [+3.340, +5.716] | +4.505 [+3.340, +5.716] | 45.117% → 33.203% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-monet-A4000000-w1024-d3-s42-serving-r1000000.json) |
| monet / serving | 16,000,000 | 15.749% → 21.003% | +5.254 [+4.186, +6.374] | +3.333 [+2.630, +4.050] | 84.180% → 75.195% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-monet-A4000000-w1024-d3-s42-serving-r16000000.json) |
| monet / serving | 4,000,000 | 35.260% → 40.195% | +4.935 [+3.737, +6.146] | +4.818 [+3.717, +5.957] | 66.797% → 57.227% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-monet-A4000000-w1024-d3-s42-serving-r4000000.json) |
| monet / serving | 92,722,800 | 4.883% → 8.451% | +3.568 [+2.793, +4.303] | +0.879 [+0.553, +1.211] | 95.801% → 87.793% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-monet-A4000000-w1024-d3-s42-serving-r92722800.json) |
| openalex / clean | 1,000,000 | 27.441% → 33.424% | +5.983 [+4.863, +7.123] | +5.983 [+4.863, +7.123] | 71.680% → 61.328% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-openalex-A4000000-w1024-d3-s42-clean-r1000000.json) |
| openalex / clean | 4,000,000 | 12.656% → 19.271% | +6.615 [+5.612, +7.617] | +4.570 [+3.685, +5.482] | 87.891% → 76.367% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-openalex-A4000000-w1024-d3-s42-clean-r4000000.json) |
| openalex / clean | 6,275,644 | 9.010% → 15.514% | +6.504 [+5.553, +7.441] | +3.822 [+3.079, +4.596] | 92.090% → 81.445% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-openalex-A4000000-w1024-d3-s42-clean-r6275644.json) |
| openalex / serving | 1,000,000 | 27.461% → 33.835% | +6.374 [+5.267, +7.520] | +6.374 [+5.267, +7.520] | 73.340% → 60.547% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-openalex-A4000000-w1024-d3-s42-serving-r1000000.json) |
| openalex / serving | 16,000,000 | 4.889% → 9.792% | +4.902 [+4.069, +5.716] | +1.914 [+1.445, +2.383] | 95.215% → 87.109% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-openalex-A4000000-w1024-d3-s42-serving-r16000000.json) |
| openalex / serving | 18,275,644 | 4.440% → 9.004% | +4.564 [+3.828, +5.313] | +1.829 [+1.380, +2.292] | 95.508% → 87.695% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-openalex-A4000000-w1024-d3-s42-serving-r18275644.json) |
| openalex / serving | 4,000,000 | 12.969% → 19.434% | +6.465 [+5.430, +7.500] | +4.375 [+3.529, +5.189] | 88.379% → 77.148% | [Full profiles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/density-contrast-openalex-A4000000-w1024-d3-s42-serving-r4000000.json) |

## Does broad geometry survive, and is the frame stable?

Primary projection requires exact canonical-batch order/content/singleton parity. Broad geometry uses the fixed16384-point alignment-check panel, with1024 queries and five neighborhood scales. This panel does not establish full-corpus broad fidelity. Two-dimensional changes also report movement after alignment fitted on a separate panel.

- monet / Negative window: [QNX/RNX, trustworthiness, continuity and movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/geometry-monet-A1000000-w1024-d2-s42-window500k.json).
- monet / Native 3D: [QNX/RNX, trustworthiness, continuity and movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/geometry-monet-A4000000-w1024-d3-s42.json).
- monet / Coverage selection: [QNX/RNX, trustworthiness, continuity and movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/geometry-monet-coverage1000000-w1024-d2-s42.json).
- openalex / Negative window: [QNX/RNX, trustworthiness, continuity and movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/geometry-openalex-A1000000-w1024-d2-s42-window500k.json).
- openalex / Native 3D: [QNX/RNX, trustworthiness, continuity and movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/geometry-openalex-A4000000-w1024-d3-s42.json).
- openalex / Coverage selection: [QNX/RNX, trustworthiness, continuity and movement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/geometry-openalex-coverage1000000-w1024-d2-s42.json).

## Does network capacity change the useful3D range?

[The separately registered global capacity/dimension comparison](capacity-dimension.md) adds width2048/native3D at4M support in both datasets. Retained controls complete the width/dimension factorial; matched successful updates, paired interactions, dense fixed-target controls and broad geometry stay separate from local-window results.


## Can reusable local charts extend universality?

The owner reopened local layouts. [Reusable atlas experiment](hierarchy-atlas-report.md), [seam and fallback study](seam-report.md), [complete insertion cost](insertion-performance.md), [3D detail with retained overview](native3d-detail.md), [overview-window charts](overview-charts.md), [larger fitted support and insertion index](native-support.md), [window coverage findings](hierarchy-window-report.md), [3D arrival-objective factorial](anchor-dimension.md) and the [registered hierarchy/window extension](hierarchy-plan.md) for seam, insertion and end-to-end cost questions. Fixed feed-forward maps and local-chart contracts remain separate. This branch does not depend on a positive native3D, coverage or sampler result.

## Validity, utility and promotion

Validity gates and exact artifact identities precede dependent results. Mechanism claims stay within the registered intervention. Utility retains the full quality, tail, coverage, density, movement and cost profile. Promotion is not assessed. A failed useful-effect margin does not reject a technique family; an unadmitted comparison is unresolved.

