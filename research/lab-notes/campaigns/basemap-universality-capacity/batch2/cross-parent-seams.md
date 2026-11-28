# Parent alignment and cross-parent seams

[Design](cross-parent-seams-plan.md) · [Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-cross-parent-seams-v1.json) · [Parent frames](parent-frames.md) · [Synthesis](window-synthesis.md)

H30 tests whether H29’s within-parent improvement extends across parent boundaries. The same exposed query is evaluated in its owner and one neighboring fine chart. The alternate chart is selected by the nearest shared face in the fixed2D overview, separately within and across parents; corner-only contacts are excluded. No new fit, transform or reference population is introduced.

The three display versions are the original overview frame and H29’s frozen rigid/similarity frames. Raw owner fine and parent coordinates reproduce their retained snapshots exactly. Owner lookup, quality, coverage and density stay unchanged. Off-owner discrepancies are counterfactual same-point measurements, not observed navigation jumps or continuity bounds.

Full bounds: 0.178 GPU-stage hours, 1.033 CPU-core hours and 0.031 GiB. CPU analysis proceeds independently after each placement worker.

**Family-label correction:** the original coordinate archive retained all 5,120 family labels beside the 1,024 selected query coordinates. The first analysis used the prefix labels. Both label sets have 1,024 distinct families, so point measurements, means, tails and unit counts are unchanged. The separate CPU analysis selects the correct labels and recomputes the same bootstrap intervals; original intervals are superseded. No coordinates or fits are repeated. [Repair registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-cross-parent-seams-family-v2.json).

![Frame alignment reduces within-parent discrepancies and increases cross-parent discrepancies](figures/cross-parent-seams-family-v2.svg)

## OpenAlex

### within parent

Eligible: 1024/1024 exposed families. Distances use the same fixed overview RMS.

| Frame | Fine-chart discrepancy | Parent discrepancy | Owner child/parent | Alternate child/parent | Change in fine discrepancy [95% CI] |
|---|---:|---:|---:|---:|---|
| overview | 0.2664 | 0.0000 | 0.2200 | 0.2016 | +0.0000 [+0.0000, +0.0000] |
| rigid | 0.1138 | 0.0000 | 0.0983 | 0.1262 | -0.1526 [-0.1595, -0.1454] |
| similarity | 0.1056 | 0.0000 | 0.0899 | 0.1209 | -0.1608 [-0.1688, -0.1526] |

Near/far face-distance quartile cutoffs: 0.0293/0.1188 overview RMS. Full records include both proximity cohorts, original boundary cohorts, tails, per-parent groups, eligible fractions and exact chart-pair counts.

### cross parent

Eligible: 1005/1024 exposed families. Distances use the same fixed overview RMS.

| Frame | Fine-chart discrepancy | Parent discrepancy | Owner child/parent | Alternate child/parent | Change in fine discrepancy [95% CI] |
|---|---:|---:|---:|---:|---|
| overview | 0.3316 | 0.5416 | 0.2151 | 0.2462 | +0.0000 [+0.0000, +0.0000] |
| rigid | 0.5205 | 0.5416 | 0.0965 | 0.1187 | +0.1889 [+0.1785, +0.1988] |
| similarity | 0.5195 | 0.5416 | 0.0882 | 0.1098 | +0.1879 [+0.1780, +0.1974] |

Near/far face-distance quartile cutoffs: 0.0339/0.1389 overview RMS. Full records include both proximity cohorts, original boundary cohorts, tails, per-parent groups, eligible fractions and exact chart-pair counts.

[Full absolute/paired uncertainty, residuals, movement and source artifacts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/cross-parent-seams-family-v2/seams.json). The parent jump is invariant across display arms. The fine-jump vector decomposes into the parent-jump vector plus child/parent residual difference; their norms cannot be added as causal contributions.

## MONET

### within parent

Eligible: 1024/1024 exposed families. Distances use the same fixed overview RMS.

| Frame | Fine-chart discrepancy | Parent discrepancy | Owner child/parent | Alternate child/parent | Change in fine discrepancy [95% CI] |
|---|---:|---:|---:|---:|---|
| overview | 0.3278 | 0.0000 | 0.2677 | 0.2509 | +0.0000 [+0.0000, +0.0000] |
| rigid | 0.0832 | 0.0000 | 0.0750 | 0.0905 | -0.2446 [-0.2527, -0.2363] |
| similarity | 0.0504 | 0.0000 | 0.0656 | 0.0792 | -0.2774 [-0.2863, -0.2681] |

Near/far face-distance quartile cutoffs: 0.0315/0.1456 overview RMS. Full records include both proximity cohorts, original boundary cohorts, tails, per-parent groups, eligible fractions and exact chart-pair counts.

### cross parent

Eligible: 965/1024 exposed families. Distances use the same fixed overview RMS.

| Frame | Fine-chart discrepancy | Parent discrepancy | Owner child/parent | Alternate child/parent | Change in fine discrepancy [95% CI] |
|---|---:|---:|---:|---:|---|
| overview | 0.3302 | 0.5730 | 0.2654 | 0.2852 | +0.0000 [+0.0000, +0.0000] |
| rigid | 0.5639 | 0.5730 | 0.0746 | 0.0877 | +0.2338 [+0.2246, +0.2430] |
| similarity | 0.5634 | 0.5730 | 0.0661 | 0.0752 | +0.2332 [+0.2246, +0.2422] |

Near/far face-distance quartile cutoffs: 0.0304/0.1414 overview RMS. Full records include both proximity cohorts, original boundary cohorts, tails, per-parent groups, eligible fractions and exact chart-pair counts.

[Full absolute/paired uncertainty, residuals, movement and source artifacts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/cross-parent-seams-family-v2/seams.json). The parent jump is invariant across display arms. The fine-jump vector decomposes into the parent-jump vector plus child/parent residual difference; their norms cannot be added as causal contributions.

Validity, mechanism, utility and promotion remain separate. No perceptual threshold or promotion was registered. The unchanged [H24 quality and insertion costs](finer-support.md) remain applicable to raw owner lookup. These results concern one nearest adjacent chart per class/query, not all boundary interactions.
