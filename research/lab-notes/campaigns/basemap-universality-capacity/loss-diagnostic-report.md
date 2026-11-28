# Why can relation loss rise while neighbor ranks improve?

Updated 2026-10-29T13:03:21.378863+00:00. [Campaign](README.md) · [Question report](report.md) · [Register](register.md) · [Resources](operations.md)

This bounded diagnostic was registered after the conflicting calibration curves became visible. At each saved checkpoint, one global map scale is fitted on the first 128 calibration queries and evaluated on the last 128. The relation targets are neighbors within a 16,384-record panel; they are coarser than training-graph targets. Original models, retrieval results and stopping gates remain unchanged.

Positive loss changes are worse. Negative changes are better. The intervals below resample the 128 heldout calibration-query families and are conditional on each fixed model. Uniform scale preserves Euclidean ranks mathematically, while changing the UMAP-kernel relation probabilities.

| Model | Late map RMS ratio | Raw heldout loss change [95% CI] | Scale-adjusted heldout loss change [95% CI] | Source |
|---|---:|---|---|---|
| monet-A1000000-w1024-d2-s42 | 1.3065 | +0.04232 [+0.019, +0.065] | -0.00849 [-0.020, +0.003] | [monet-A1000000-w1024-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/monet-A1000000-w1024-d2-s42.json) (gsv) |
| monet-A1000000-w2048-d2-s42 | 1.2040 | +0.05970 [+0.033, +0.090] | -0.00346 [-0.014, +0.007] | [monet-A1000000-w2048-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/monet-A1000000-w2048-d2-s42.json) (gsv) |
| monet-A4000000-w1024-d16-s42 | 1.0823 | +0.02336 [+0.011, +0.037] | -0.00422 [-0.012, +0.003] | [monet-A4000000-w1024-d16-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/monet-A4000000-w1024-d16-s42.json) (gsv) |
| monet-A4000000-w1024-d2-s42 | 1.2420 | +0.03823 [+0.019, +0.059] | -0.00767 [-0.016, +0.001] | [monet-A4000000-w1024-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/monet-A4000000-w1024-d2-s42.json) (gsv) |
| monet-A4000000-w2048-d2-s42 | 1.2392 | +0.01341 [-0.028, +0.046] | -0.01814 [-0.037, -0.004] | [monet-A4000000-w2048-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/monet-A4000000-w2048-d2-s42.json) (gsv) |
| openalex-A1000000-w1024-d2-s42 | 1.1710 | +0.04408 [+0.027, +0.063] | -0.00373 [-0.011, +0.004] | [openalex-A1000000-w1024-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/openalex-A1000000-w1024-d2-s42.json) (gsv) |
| openalex-A1000000-w2048-d2-s42 | 1.1446 | +0.04124 [+0.023, +0.061] | +0.00373 [-0.008, +0.016] | [openalex-A1000000-w2048-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/openalex-A1000000-w2048-d2-s42.json) (gsv) |
| openalex-A4000000-w1024-d16-s42 | 1.0605 | +0.04925 [+0.035, +0.063] | -0.00414 [-0.011, +0.002] | [openalex-A4000000-w1024-d16-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/openalex-A4000000-w1024-d16-s42.json) (gsv) |
| openalex-A4000000-w1024-d2-s42 | 1.1401 | +0.04309 [+0.027, +0.059] | +0.00131 [-0.005, +0.007] | [openalex-A4000000-w1024-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/openalex-A4000000-w1024-d2-s42.json) (gsv) |
| openalex-A4000000-w2048-d2-s42 | 1.0504 | +0.00967 [-0.026, +0.036] | -0.00371 [-0.019, +0.006] | [openalex-A4000000-w2048-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/scale-diagnostics/openalex-A4000000-w2048-d2-s42.json) (gsv) |

When adjustment removes rising heldout loss, the raw loss increase can be explained partly by global size rather than worse ordering of neighbors. This does not establish convergence or explain all local changes. A matched longer fit and a separately defined sample of the actual training objective would distinguish continued optimization from mismatch between the panel diagnostic and training targets. Fitted-panel and calibration positive/negative losses, every scalar, map radii and original B15 curves remain in the source artifacts.
