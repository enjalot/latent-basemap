# Persistent2D/3D maps: evolving research report

Updated 2026-10-31T09:17:39.063100+00:00.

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

[The separately registered global capacity/dimension comparison](capacity-dimension.md) adds width2048/native3D at4M support in both datasets. Retained controls complete the width/dimension factorial; matched successful updates, paired interactions, dense fixed-target controls and broad geometry stay separate from local-window results. [The full-population follow-up](capacity-full-corpus.md) extends the same models to the largest eligible clean and serving populations without another fit.


## Can reusable local charts extend universality?

The owner reopened local layouts. [Reusable atlas experiment](hierarchy-atlas-report.md), [seam and fallback study](seam-report.md), [complete insertion cost](insertion-performance.md), [3D detail with retained overview](native3d-detail.md), [overview-window charts](overview-charts.md), [larger fitted support and insertion index](native-support.md), [window coverage findings](hierarchy-window-report.md), [3D arrival-objective factorial](anchor-dimension.md), [chart translation seam diagnostic](frame-translations.md), [adjacent-window coverage ceilings](overlap-coverage.md), [fixed-atlas population stress](window-population.md), [3D detail in fixed overview windows](overview-detail-dimension.md), [four-million fixed-window results](window-four-million.md), [matched overlapping charts](overlap-geometry-arrival.md), [16 versus 64 windows](finer-atlas.md), [original DINO targets](pca-source.md), [larger support in fixed windows](local-support.md) and the [registered hierarchy/window extension](hierarchy-plan.md) for seam, insertion and end-to-end cost questions. Fixed feed-forward maps and local-chart contracts remain separate. This branch does not depend on a positive native3D, coverage or sampler result.

## Validity, utility and promotion

Validity gates and exact artifact identities precede dependent results. Mechanism claims stay within the registered intervention. Utility retains the full quality, tail, coverage, density, movement and cost profile. Promotion is not assessed. A failed useful-effect margin does not reject a technique family; an unadmitted comparison is unresolved.

## What have the window investigations changed?


Reviewed October 31, 12:58 AM Eastern. This is the evolving scientific synthesis for the active 36-hour batch. The objective is still useful **2D/3D coordinates for many unseen points**. A global function assigns one persistent coordinate. A reusable atlas assigns a persistent coordinate in a named chart behind a fixed overview. Neither contract refits old points when arrivals are added. Local charts introduce routing, boundary and cross-scale questions that a single map does not have.

The strongest conclusion is a separation of problems: extra dimension and denser insertion support help; population crowding and boundary exclusion remain substantial; accurate local placement is harder than approximate coordinate regression; improving agreement between charts can damage their agreement with the overview. Efficient coordinate lookup would not by itself solve those geometry problems.

## How much does a fixed global map improve?

The full-horizon width 1024/2048 × dimension 2/3 comparison is complete at 4M training support in both datasets. At the full clean populations, increasing width within 3D improves B15 by **0.443 [0.143, 0.768] percentage points in OpenAlex** and **0.273 [0.026, 0.521] in MONET**. Increasing dimension at width 2048 adds **1.022 [0.729, 1.321]** and **0.937 [0.729, 1.165] pp**. These are useful measured directions, with increased computation and no general scaling-law claim. [Capacity controls](capacity-dimension.md) · [Full-population results](capacity-full-corpus.md).

Absolute tight recovery is still weak. The wider global 3D map recovers **2.057% / 1.380%** of source-neighbor mass within its nearest 15 map points at the full clean OpenAlex/MONET populations; **77.64% / 84.47%** of queries recover none. Broader B2000 recovery is **49.82% / 39.66%**. Current-target and fixed-original-target profiles distinguish changing neighbors from added competition. The missing size/width/depth cells remain missing, and high-dimensional diagnostics do not replace the persistent 2D/3D objective.

## Do reusable local maps scale better as unseen points arrive?

Native 3D, attraction-based insertion and denser anchors provide useful local improvements. In 16 fixed windows, increasing support from 65k to 262k improves 4M B15 by **1.563 [1.133, 1.992] pp / 2.357 [1.712, 3.001] pp** in OpenAlex/MONET. At fixed new geometry, denser insertion anchors help all three fixed budgets. New geometry with the old anchors has unresolved B15 effects. This separates support for placing an arrival from support used to fit a chart; it is not an equal-compute factorial. [Support controls](local-support.md).

The same stronger charts have now been evaluated at the complete clean populations. All overlapp ing reference coordinates, overview positions and owners remain exactly unchanged.

| Dataset / clean references | Windows | B15 recovery, % | B250, % | B2000, % | Zero B15, % |
|---|---:|---:|---:|---:|---:|
| OpenAlex /6,275,644 |16|2.878|19.538|42.083|73.05|
| OpenAlex /6,275,644 |64|3.014|18.932|35.690|71.39|
| MONET /69,722,800 |16|2.240|13.965|39.922|78.03|
| MONET /69,722,800 |64|2.161|13.548|39.193|76.86|

These local profiles are not a paired head-to-head comparison with the global table above: the evaluation contracts and query roles differ. The full local studies use matched CPU-float 64 source targets and explicit 4M bridges. Within 16 windows, 3D adds **1.393 [1.087, 1.712] / 1.029 [0.729, 1.309] pp B15** over 2D, with the registered dimension guards passing. Yet MONET's 3D B15 falls from 8.014% at 4M to 2.240% at 69.72M, and fixed-old-target losses are larger. More points compete in an unchanged low-dimensional geometry. [Full local profiles](full-window-population.md).

## What limits finer windows and overlap?

More windows do not establish a tight-detail gain at either full population. The 64-minus 16 B15 effects are unresolved. OpenAlex loses **6.393 [5.124, 7.676] pp B2000**. MONET's fixed-B2000 effect is unresolved at **−0.729 [−1.986, 0.508] pp**, but it loses 10.443pp source coverage and 8.887pp recovery at a budget of 1% of references. An unresolved fixed-budget difference is not equivalence. [Full partition comparison](finer-full-population.md).

The mechanism controls explain why. At 1M, restricting visibility from 16 to 64 windows while keeping coordinates exact loses **12.331 / 8.607 pp B2000**. Retained targets can rank better, but excluded targets outweigh that gain. Restricting anchors in the same geometry then loses about 0.6pp B15; fitting the fine geometry at those same anchors and visibility recovers **0.931 [0.501, 1.361] / 0.768 [0.221, 1.328] pp**. These are ordered interventions, not pure capacity effects or a complete factorial. [Visibility, anchors and geometry](window-mechanism.md) · [4M exclusion decomposition](finer-exclusion.md).

Overlap provides a different tradeoff. Merely exposing adjacent charts left more than 99.9% of newly visible target mass beyond B2000. Fitting actual overlapp ing contexts, with matched attraction insertion, improves B2000 by 10.241pp in OpenAlex and 11.494pp in MONET. OpenAlex loses 1.403pp B15; MONET's tight effect is unresolved. Persistent coordinates in multiple charts require extra placement and storage. [Matched overlapp ing geometry](overlap-geometry-arrival.md) · [Visibility failure mechanism](overlap-gain-loss.md).

## Is poor new-point placement a capacity or objective problem?

The tested small learned chart functions are faster for batches but fail every teacher-preservation guard. More width does not establish a tight-detail gain. Longer training reduces training error sharply while leaving a substantial query gap; OpenAlex broad recovery worsens, MONET improves. Broader supervision at fixed model and work nearly halves query coordinate MSE and improves B15 by **0.605 [0.313, 0.892] / 0.814 [0.326, 1.309] pp**, but neither lower bound clears the registered 0.5pp useful-effect margin. Teacher top 15 retention remains only **2.01% /4.40%**. Coverage explains part of the gap; a different objective or function class remains plausible. [Capacity/work](chart-capacity-work.md) · [Broader supervision](chart-supervision.md).

Source-local affine reconstruction is a supported negative finding for one fixed recipe. It reconstructs source vectors more closely while losing both tight and broad map quality against positive interpolation and attraction in both datasets. Box extrapolation is uncommon, so catastrophic extrapolation alone is insufficient. On 512 self-excluded fitted probes, affine loses 8.24pp/3.15pp B15 relative to fitted coordinates, while attraction is much closer. Unseen distribution shift is not required for this failure. These probes influenced the fits; they do not estimate a causal fitted advantage or unseen generalization gap. [Affine comparison](local-affine.md) · [Fitted-position diagnosis](fitted-roundtrip.md).

H37 completes two independent changes at fixed labels and updates. Nearly parameter-matched depth improves B15 by **0.475 [0.156, 0.775] / 0.781 [0.306, 1.302] pp** in OpenAlex/MONET, with larger B250 gains, but neither lower bound clears the registered +0.5pp usefulness margin and teacher preservation still fails. Radius weighting reallocates precision: densest-quarter query MSE falls about30%/43%, while sparsest-quarter MSE rises32%/92% and overall broader recovery worsens. Cohort differences are descriptive, not new paired significance tests. [Complete controls and figure](chart-resolution-depth.md).

H39 then changes function allocation while holding the same16 visible charts and source coverage fixed: four36-wide functions replace one128-wide function per chart, with1.02% more total parameters. B15 changes remain unresolved; B2000 falls **3.021 [2.207, 3.900] / 2.383 [1.680, 3.105] pp**. Training and query MSE both worsen. Forcing the neighboring internal function produces median discrepancies of10.4/98.7 teacher-neighborhood radii; this is a counterfactual extrapolation, not a measured navigation jump. Local prediction also costs more. [Function allocation, seams and serving](chart-piecewise.md).

H40 extends the frozen H25, depth and piecewise functions to4M references in both datasets. Every old1M coordinate and all5120 queries remain exact. Depth-minus-H25 at4M changes B15 by **+0.117 [−0.098, +0.326] / +0.671 [+0.325, +1.016] pp**, and B2000 by **+4.401 [+3.437, +5.378] / +3.125 [+2.142, +4.082] pp**. Broad gains persist, but original usefulness/teacher-preservation bundles still fail. The piecewise broad deficit remains. Fixed-original targets separate competition from source-target replacement; unchanged coordinates alone do not ensure useful detail at larger populations. [Population mechanism and figure](chart-population.md).

H41 directly supervises local teacher ordering at the same H25 function/initialization/query updates, adding extra positive/negative input work. The fixed0.01BCE recipe lowers full training-pair error but loses B15 **0.592 [0.306,0.905] / 0.990 [0.403,1.608] pp** and B2000 **5.859 [4.883,6.927] / 8.548 [7.318,9.766] pp**. Query MSE rises0.068→0.370 /0.054→0.878. [Original loss result](chart-neighbor-objective.md).

The bounded H42 diagnostic explains a loss-scale incentive: even a constant point per parent beats H25 under the tested diagnostic objective in all16 parents of both datasets. The aggregate crossover coefficients are0.00022988 /0.0000049049, far below0.01. Pair ordering improves only53.1→57.2% /53.3→57.9%, while chart RMS radii fall to0.380–0.706 /0.028–0.384 times H25. Uniform scaling preserves within-parent ranks, so contraction alone cannot explain the quality loss. A radius-matched uniform H25 control also has lower query MSE than H41 by0.125 [0.093,0.162] /0.212 [0.190,0.234]. Additional geometric distortion matters. These are full-bank/exploratory controls, not a unique optimizer-path proof. [Loss-scale diagnosis](chart-objective-scale.md).

H43 then fixes one coefficient from the training-only crossover rule, at one tenth of that crossover: **2.30×10⁻⁵ /4.90×10⁻⁷**. It recovers B2000 relative to H41 by **4.277 [3.340,5.208] /6.895 [5.762,7.988] pp**, but remains below H25 by **1.582 [0.840,2.298] /1.654 [1.035,2.337] pp**. Fine effects versus H25 are unresolved, and teacher-preservation guards fail. Scale explains part of the original failure; this single calibrated recipe is not a complete repair. It was fixed before new training outcomes, with no coefficient sweep. [Calibration, profiles and figure](chart-scaled-objective.md).

Genuine sharing between learned scales remains an independent open question. None of these controls establishes scale sharing or cross-dataset transfer.

## What do global and local maps trade on exactly matched roles?

H45 compares the frozen wide global3D map with native16/64 maps on the same1M references,1,024 queries and source targets. Pure owner restriction is evaluated first while holding global coordinates fixed; the remaining local-map difference bundles training, geometry, support and insertion.

OpenAlex native16/64 gain **0.944 [0.280,1.621] /1.048 [0.306,1.778] pp B15**, but lose **11.595 [9.857,13.275] /23.763 [21.816,25.612] pp B2000** versus the global map. MONET B15 gains **0.579 [−0.326,1.550] /0.482 [−0.456,1.471] pp** remain unresolved, while B2000 falls **14.505 [12.734,16.289] /23.236 [21.386,25.202] pp**. Most broad loss comes from visibility restriction; the remaining local-map bundle modestly recovers some of it. Every original combined usefulness guard fails. [Paired profiles, decomposition and figure](global-window-bridge.md).

H50 extends the matched comparison to4M and the full populations, with shared CPU-FP64 source targets and one qualified CPU-FP32 global coordinate path. At6.28M, OpenAlex native16/64 gain **0.820 [0.436,1.198] /0.957 [0.534,1.387] pp B15**, but lose **7.741 [5.879,9.661] /14.134 [12.064,16.192] pp B2000**. At69.72M, MONET gains **0.859 [0.521,1.198] /0.781 [0.475,1.094] pp B15** and **2.533 [1.471,3.561] /2.116 [1.119,3.066] pp B250**. Its B2000 differences are **+0.260 [−1.361,2.005] /−0.469 [−2.207,1.348] pp**, unresolved rather than equivalent. No complete original utility guard passes. [Full comparison and figure](global-window-full.md) · [Exact selected-query examples](global-window-full-cases.html).

Keep global and reusable-window maps as separate baselines. The earlier1M broad penalty does not establish a universal full-population ranking: the MONET tradeoff changes substantially with population. Both systems' absolute quality declines even when the relative window advantage improves. H50 bundles visibility, geometry, training support and insertion; its population interaction does not separate added competition from source-neighbor replacement. The visibility-only decomposition remains a1M result. Neither comparison is equal-compute evidence.

The existing reachability tails make the coverage limitation concrete. At full population, **27.25/54.69% of OpenAlex queries** and **17.87/30.57% of MONET queries** cannot recover half their source-neighbor mass in the selected16/64window, even at unlimited inspection budget. Native required-budget medians exclude those unreachable queries; a lower conditional median is not an unconditional advantage. The global map can eventually reach every target, but its empirical90th-percentile budget to recover half is about114,747/120,869 points. These are descriptive summaries on1,024 exposed queries, not a new adequacy threshold or confidence claim. The full report also displays the retained source-distance excess tails, with its FP64/global versus FP32/native arithmetic limitation.

## Do broader training neighborhoods preserve useful detail?

H33 compares fixed 15, fixed 64 and capped old-support-radius targets at the same 262k support,16 windows,3D,initialization and attraction insertion. At 4M, neither new target establishes a B15 gain. B250 declines: fixed 64 changes **−1.302 [−1.934, −0.710] / −0.951 [−1.764, −0.156] pp**, and capped radius changes **−0.859 [−1.510, −0.202] / −1.497 [−2.331, −0.722] pp**. About 38%/36% of radius rows hit the 64-neighbor cap, so this is not an uncapped radius test. Different graph work is also part of the intervention. [Complete target comparison](locality-target.md).

H35 narrows the explanation. On the same equal-window training probes, fixed 64 loses **3.581 [2.721, 4.466] /4.779 [3.685, 5.859] pp B15 at fitted positions**; capped radius loses **3.164 [2.279, 4.063] /4.089 [2.995, 5.157] pp**. The target-by-placement interaction does not establish an additional worsening insertion gap. Some interactions are positive, and broad fitted B2000 recovery can improve slightly. Fine loss already exists in the fitted geometry, consistent with a neighborhood-scale tradeoff. This does not prove the sole cause of the separate unseen result or reject radius objectives generally. [Matched fitted/insertion diagnostic](locality-roundtrip.md).

## Can a hierarchy have small seams and a useful overview?

Rigid alignment of each fine chart to its actual 3D parent helps inside a parent without shrinking chart distances. It increases disagreement across parents: mean fine discrepancy becomes **0.520 /0.564 overview RMS**, versus 0.332/0.330 in the original overview frame. The parent maps disagree by 0.542/0.573. These are counterfactual same-point discrepancies across actual shared faces, not observed navigation jumps or continuous-seam bounds. [Parent alignment](parent-frames.md) · [Corrected cross-parent evidence](cross-parent-seams.md).

H34 moves each parent and its four children together using a training-only exact translation solution. The parent-target version reduces cross-parent fine discrepancy to **0.140 /0.086**, about **73% /85%**, preserving within-parent and child-parent vectors. But owner/overview disagreement rises **0.215→0.680 /0.277→0.697**, with large version movement. Fitting directly to child seams produces a similar tradeoff. Thus constant relative placement explains much of the seam, but minimizing local disagreement does not establish useful global placement. Within-face variation and graph-cycle residuals bound this translation class only. [Whole-parent translations](parent-group-offsets.md).

H44 directly probes finite internal crossings of H39’s piecewise function. Of32 fixed endpoint pairs per dataset, **30/31** yield a valid bounded path. At median input gaps near1e-8, the piecewise jump remains **0.155/0.282 parent RMS**; ordinary H25/depth functions are near1e-7. Forcing both heads at the *same* midpoint reproduces the piecewise jump, isolating disagreement between learned functions. The three missing brackets remain unresolved. These selected synthetic paths do not measure natural seam frequency. [Finite paths and figure](chart-boundary-paths.md).

H46 isolates an independent overview effect. Float64 neighbors shift where the router changes, but re-located crossings retain median root gaps of **0.050/0.077 overview units**. The first14 selected neighbors agree across every completed final bracket; the15th changes in23/30 and21/31. Subtracting the final anchor’s weight reduces the median gap to zero at public precision, with no fallback in these probes, while changing at least one owner in every bracket. This identifies a cutoff mechanism; it does not establish global continuity or repair learned-head mismatch. [Precision and cutoff controls](root-cutoff-diagnostic.md).

H47’s end-to-end repair stopped at its original cost gates, before quality outcomes. H48's separately registered fixed bulk-cost diagnostic admits the same map under the unchanged1,800-second bound and completes both datasets. At64windows, B2000 improves **2.064 [0.970,3.164] /3.079 [2.018,4.128] pp**; B250 also improves. Tight-budget effects remain unresolved, and no zero-recovery safeguard passes. Root changes alter **14.2/27.0%** of OpenAlex query owners at16/64windows and **11.2/19.7%** in MONET. The old finite root brackets show zero median public-coordinate jump after taper; this is not a proof of continuity. Whole insertion times remain similar. [Original unresolved attempt](tapered-root-pipeline.md) · [Completed quality/movement/cost profile](tapered-root-bulk.md).

H49 accounts for every recovered target. At64windows, newly visible source neighbors contribute **+9.102/+7.305 pp B2000**, while removed neighbors cost **7.018/4.245 pp**; common-target ranking contributes little to the broad net gain. At B15, common-target ranking losses offset much of the new visibility benefit. On unchanged-owner queries, exact unchanged query and common-target coordinates isolate competitor-pool effects. Changed-owner effects still mix new geometry and competition. These cohorts are descriptive, not randomized treatment groups. [Exact target decomposition](root-routing-decomposition.md).

The next hierarchy question needs an explicit overview constraint and genuinely learned scale functions, with independent-chart and parameter-sharing controls. Repeating the existing free/guarded translation recipe or treating frame alignment as learned sharing would not resolve it.

## What does serving a fixed map cost?

For the stronger 64-window map at 4M, static index builds take **1.007 /0.966 seconds**, singleton B15 queries **0.041 /0.043 ms**, and 1024-query B2000 batches **736 /729 ms** on this workstation. The index uses only existing chart coordinates; all owners pass full dense numerical checks. [All timing and memory observations](strong-window-lookup.md).

Placing a new point is a separate path. Index-only timing omits encoding, placement, updates, network and rendering. Three ordered shared-host observations do not establish production latency tails.

H36 completes static serving at the full **6,275,644 /69,722,800** clean references. Index builds take **1.464 /21.671s**, singleton B15 queries **0.040 /0.067ms**, and 1,024-query B2000 batches **688 /743ms**. Both full maps match the old coordinate/owner/source/ID hashes exactly; all 64 owner dense oracles pass. MONET current process RSS grows from 2.266 to 7.341 GiB during indexing; cumulative peak is 8.155 GiB and includes reconstruction. These are process measurements, not isolated index allocation. Whole workers, including exact-map reconstruction and indexing, take 332/3,553 seconds, so warm lookup must not be confused with preparation. [Full index costs and scope](full-window-lookup.md).

H38 completes a separate update contract at1M base rows and up to512 preplaced arrivals, in both16/64 maps and datasets. The final256-row append takes **0.410–0.471ms**, while a full rebuild takes **202–242ms** plus about2ms array assembly. Buffering costs more per request: batch512 B15 is **22.0–22.8ms** versus **13.0–13.4ms** rebuilt; B2000 is **457–468ms** versus **337–347ms**. Every timed result matches between strategies, including clicked-point self-exclusion witnesses, and old coordinates remain unchanged. This establishes a small-arrival maintenance tradeoff; no sustained-stream threshold or full69.7M update is inferred. [Exact update contract and all timings](window-index-updates.md).

H51 moves immutable source lookup state into GPU memory while preserving the map exactly. Both resident modes reproduce all **1M references and5,120 queries** in both root versions and16/64layouts. Whole singleton medians fall **53–64→9–10ms** for OpenAlex and **152–161→99–100ms** for MONET. The1024-row medians become **44/61ms** and **156/169ms** at16/64windows. Root lookup tensors use0.188GiB; root plus both complete layouts1.694GiB. Cold prototype entry remains44.9/74.3s and includes research verification state. MONET source retrieval/PCA dominates the remaining singleton cost. All arms keep both layouts/all caches resident, so process peaks are not per-arm isolation. This is a fixed-map memory/cost tradeoff, independent of the root repair or teacher-quality outcomes. [Complete cost profile, ranges and figure](resident-windows.md).

## Scope, certainty and next decisions

Validity, mechanism, utility and promotion remain separate in each linked report. Except for explicitly training-only studies, intervals condition on fixed fits and exposed development query families. Neither two datasets nor deterministic request parity establishes fit/draw interchangeability, transfer or universality. Confirmation and predecessor reserves remain sealed. No technique family is rejected because a particular promotion or cost gate fails.

H30's original analysis associated prefix family labels with selected query positions. Its separately registered correction preserves every nonfamily measurement, mean, tail, cohort and eligibility count; corrected bootstrap intervals supersede the original ordering. The main within/cross-parent conclusions survive. Original artifacts and failure charges remain available.

The next investments should distinguish **neighborhood-preserving learned placement**, **jointly constrained learned hierarchy**, and **the remaining global capacity/transfer controls**. The original medium 8D/16D, neural radius/full-horizon negative-window controls, missing 2D size/width cells and leave-group-out transfer are still unrun; replication remains deferred by owner preference. [Plan coverage](plan-progress.md) · [Decisions and cost forecasts](next-investigations-2026-10-30.md) · [Live accounting](resource-accounting.md).


