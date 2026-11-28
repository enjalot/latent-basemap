# Regional movement and local deformation

Updated 2026-10-29T13:03:21.417333+00:00. [Campaign](README.md) · [Global geometry](geometry-report.md) · [Register](register.md)

This diagnostic was registered after the large global width-comparison residuals were seen. Source regions come from 64 calibration-defined centroids. A global similarity, per-region translation after that global transform, and independent per-region similarities are fitted only on alignment-fit points. All residuals below use the **same supported alignment-check points** and the same full-reference RMS radius. Regions need 32 fit and 16 check points.

| Comparison | Check coverage | Global normalized RMS | With region translation | With region similarity | Source |
|---|---:|---:|---:|---:|---|
| monet-u323102-large_width_at_1m | 100.00% | 0.8185 | 0.5556 | 0.4916 | [monet-u323102-large_width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u323102-large_width_at_1m.json) (gsv) |
| monet-u323102-support_at_1024 | 100.00% | 0.9348 | 0.5866 | 0.5383 | [monet-u323102-support_at_1024.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u323102-support_at_1024.json) (gsv) |
| monet-u323102-support_at_2048 | 100.00% | 0.8763 | 0.5041 | 0.4665 | [monet-u323102-support_at_2048.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u323102-support_at_2048.json) (gsv) |
| monet-u323102-width_at_1m | 100.00% | 0.9023 | 0.5940 | 0.5350 | [monet-u323102-width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u323102-width_at_1m.json) (gsv) |
| monet-u323102-width_at_4m | 100.00% | 0.9814 | 0.5545 | 0.4937 | [monet-u323102-width_at_4m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u323102-width_at_4m.json) (gsv) |
| monet-u650874-support_at_1024 | 100.00% | 0.9170 | 0.5636 | 0.5072 | [monet-u650874-support_at_1024.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u650874-support_at_1024.json) (gsv) |
| monet-u650874-support_at_2048 | 100.00% | 0.8070 | 0.4578 | 0.4250 | [monet-u650874-support_at_2048.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u650874-support_at_2048.json) (gsv) |
| monet-u650874-width_at_1m | 100.00% | 0.7372 | 0.5265 | 0.4814 | [monet-u650874-width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u650874-width_at_1m.json) (gsv) |
| monet-u650874-width_at_4m | 100.00% | 0.9486 | 0.5610 | 0.5003 | [monet-u650874-width_at_4m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/monet-u650874-width_at_4m.json) (gsv) |
| openalex-u323102-large_width_at_1m | 100.00% | 0.5757 | 0.3990 | 0.3417 | [openalex-u323102-large_width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u323102-large_width_at_1m.json) (gsv) |
| openalex-u323102-support_at_1024 | 100.00% | 0.5612 | 0.4068 | 0.3638 | [openalex-u323102-support_at_1024.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u323102-support_at_1024.json) (gsv) |
| openalex-u323102-support_at_2048 | 100.00% | 0.6032 | 0.4209 | 0.3152 | [openalex-u323102-support_at_2048.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u323102-support_at_2048.json) (gsv) |
| openalex-u323102-width_at_1m | 100.00% | 0.6182 | 0.4159 | 0.3195 | [openalex-u323102-width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u323102-width_at_1m.json) (gsv) |
| openalex-u323102-width_at_4m | 100.00% | 0.5681 | 0.3981 | 0.3665 | [openalex-u323102-width_at_4m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u323102-width_at_4m.json) (gsv) |
| openalex-u650874-support_at_1024 | 100.00% | 0.5466 | 0.3942 | 0.3587 | [openalex-u650874-support_at_1024.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u650874-support_at_1024.json) (gsv) |
| openalex-u650874-support_at_2048 | 100.00% | 0.5363 | 0.3792 | 0.2638 | [openalex-u650874-support_at_2048.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u650874-support_at_2048.json) (gsv) |
| openalex-u650874-width_at_1m | 100.00% | 0.7184 | 0.4411 | 0.3622 | [openalex-u650874-width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u650874-width_at_1m.json) (gsv) |
| openalex-u650874-width_at_4m | 100.00% | 0.4254 | 0.3481 | 0.3195 | [openalex-u650874-width_at_4m.json](/data2/latent-basemap-research/universality-capacity-20261028/regional-geometry/openalex-u650874-width_at_4m.json) (gsv) |

A large reduction from translation supports relocation of source-defined regions as one cause of global disagreement. Remaining similarity residual measures deformation that these regional transforms do not remove. More transforms provide more flexibility; this is a mechanism diagnostic, not a new continuous map. The previously exposed check population is development evidence, not confirmation. Source regions are geometric strata, not verified semantic classes. Per-region counts, transformations, unsupported coverage and per-point errors remain in the source.

The next discriminating observations are independent draw/seed comparisons and a prospectively specified shared anchoring or regional-constraint intervention. Small corrected residuals alone do not establish interchangeable raw coordinates.
