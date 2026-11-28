# How much do representation and numerical arithmetic change the target?

Updated 2026-10-29T13:03:21.378863+00:00. [Campaign](README.md) · [Question report](report.md) · [Register](register.md) · [Resources](operations.md)

MONET’s original DINO1536 source-neighbor audit uses the same eligible IDs and clean1M reference population as PCA768. It assesses representation retention, not neural-map quality. Separately, the arithmetic audit crosses CPU/GPU coordinates with FP64/FP32 source truth on 256 calibration queries. Neither audit changes the registered primary representation or gates.

| Original-DINO panel | Queries | Mean fractional source15 overlap with PCA768 | 95% family interval | Source |
|---|---:|---:|---|---|
| calibration | 256 | 90.547% | [+89.714, +91.354]% | [original-dino-calibration-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/original-dino-calibration-v1.json) (gsv) |
| dev | 1024 | 90.651% | [+90.215, +91.081]% | [original-dino-dev-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/original-dino-dev-v1.json) (gsv) |

| Space / support / width | CPU/GPU normalized coordinate RMS | Source-truth mass overlap | Combined B15 change (pp) [95% CI] | Source |
|---|---:|---:|---|---|
| monet / 1M / 1024 | 3.94e-07 | 100.000% | +0.0000 [+0.000, +0.000] | [monet-n1000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/precision/monet-n1000000-w1024.json) (gsv) |
| monet / 1M / 2048 | 2.72e-07 | 100.000% | +0.0000 [+0.000, +0.000] | [monet-n1000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/precision/monet-n1000000-w2048.json) (gsv) |
| monet / 4M / 1024 | 5.38e-07 | 100.000% | +0.0000 [+0.000, +0.000] | [monet-n4000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/precision/monet-n4000000-w1024.json) (gsv) |
| monet / 4M / 2048 | 4.19e-07 | 100.000% | +0.0000 [+0.000, +0.000] | [monet-n4000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/precision/monet-n4000000-w2048.json) (gsv) |
| openalex / 1M / 1024 | 3.71e-07 | 100.000% | +0.0000 [+0.000, +0.000] | [openalex-n1000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/precision/openalex-n1000000-w1024.json) (gsv) |
| openalex / 1M / 2048 | 2.52e-07 | 100.000% | +0.0000 [+0.000, +0.000] | [openalex-n1000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/precision/openalex-n1000000-w2048.json) (gsv) |
| openalex / 4M / 1024 | 4.77e-07 | 100.000% | +0.0000 [+0.000, +0.000] | [openalex-n4000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/precision/openalex-n4000000-w1024.json) (gsv) |
| openalex / 4M / 2048 | 4.52e-07 | 100.000% | +0.0000 [+0.000, +0.000] | [openalex-n4000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/precision/openalex-n4000000-w2048.json) (gsv) |

Small measured arithmetic differences on this panel are local evidence, not a device-independent equivalence theorem. A low representation overlap would motivate evaluation against the original source space; it would not retrospectively invalidate correctly scoped PCA768 results.

## Unchanged maps evaluated against original DINO targets

This supplemental evaluation was registered after the source-overlap audit. All four full-horizon MONET2D models use the identical CPU coordinates,1024 dev-density queries and clean1M references as their PCA profiles. Only the source-target definition changes. Both original-DINO and PCA truth use exhaustive FP64 comparisons on their normalized FP32 vectors. The model input and training targets remain PCA768.

| Support / width | Original-DINO B15 % | Original-DINO B250 % | B15 change from PCA (pp) [95% CI] | B250 change from PCA (pp) [95% CI] | Source |
|---|---:|---:|---|---|---|
| 1M / 1024 | 9.271 | 57.858 | -0.117 [-0.273, +0.039] | -0.599 [-0.866, -0.319] | [original-target-map-monet-n1000000-w1024-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/original-target-map-monet-n1000000-w1024-v1.json) (gsv) |
| 1M / 2048 | 9.961 | 59.844 | -0.273 [-0.430, -0.117] | -0.684 [-0.957, -0.430] | [original-target-map-monet-n1000000-w2048-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/original-target-map-monet-n1000000-w2048-v1.json) (gsv) |
| 4M / 1024 | 8.626 | 58.431 | -0.345 [-0.495, -0.202] | -0.632 [-0.918, -0.352] | [original-target-map-monet-n4000000-w1024-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/original-target-map-monet-n4000000-w1024-v1.json) (gsv) |
| 4M / 2048 | 10.130 | 62.240 | -0.208 [-0.371, -0.052] | -0.579 [-0.898, -0.267] | [original-target-map-monet-n4000000-w2048-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/reports/original-target-map-monet-n4000000-w2048-v1.json) (gsv) |

These are conditional paired query intervals on exposed development evidence. All budgets, tails, coverage, inverse budgets and representation-specific source-distance excess remain linked. Exact map-neighbor identities are unchanged, and every recall difference must obey the source-distribution total-variation bound. Representation and map error fractions are not additive. No original-DINO-trained model, largest-population conclusion or confirmation result is implied.
