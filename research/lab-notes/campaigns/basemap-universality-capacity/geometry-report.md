# Do similar scores hide different geometry?

Updated 2026-10-29T13:03:21.378863+00:00. [Campaign](README.md) · [Question report](report.md) · [Register](register.md) · [Resources](operations.md)

The similarity transform is estimated on 16,384 alignment-fit points and checked on a separate 16,384-point population. Radius normalization uses the reference map on the check population. Reflection and scale are explicit. These comparisons change support or parameters; they are not the missing A/B/C × seed universality block.

| Space / comparison / updates | Native normalized RMS | Aligned normalized RMS | Scale | Reflection | Mean 15-neighbor overlap | Source |
|---|---:|---:|---:|---|---:|---|
| monet / large_width_at_1m / 323,102 | 1.3067 | 0.8185 | 0.5896 | False | 51.737% | [monet-u323102-large_width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u323102-large_width_at_1m.json) (gsv) |
| monet / support_at_1024 / 323,102 | 1.4479 | 0.9348 | 0.3587 | True | 48.523% | [monet-u323102-support_at_1024.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u323102-support_at_1024.json) (gsv) |
| monet / support_at_2048 / 323,102 | 1.3954 | 0.8763 | 0.4805 | False | 49.502% | [monet-u323102-support_at_2048.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u323102-support_at_2048.json) (gsv) |
| monet / width_at_1m / 323,102 | 1.2727 | 0.9023 | 0.4293 | False | 51.789% | [monet-u323102-width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u323102-width_at_1m.json) (gsv) |
| monet / width_at_4m / 323,102 | 1.5038 | 0.9814 | 0.1907 | True | 50.927% | [monet-u323102-width_at_4m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u323102-width_at_4m.json) (gsv) |
| monet / support_at_1024 / 650,874 | 1.3531 | 0.9170 | 0.4048 | True | 54.526% | [monet-u650874-support_at_1024.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u650874-support_at_1024.json) (gsv) |
| monet / support_at_2048 / 650,874 | 1.2440 | 0.8070 | 0.5487 | False | 55.693% | [monet-u650874-support_at_2048.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u650874-support_at_2048.json) (gsv) |
| monet / width_at_1m / 650,874 | 1.1006 | 0.7372 | 0.6950 | False | 56.885% | [monet-u650874-width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u650874-width_at_1m.json) (gsv) |
| monet / width_at_4m / 650,874 | 1.3062 | 0.9486 | 0.3075 | True | 60.068% | [monet-u650874-width_at_4m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/monet-u650874-width_at_4m.json) (gsv) |
| openalex / large_width_at_1m / 323,102 | 1.4736 | 0.5757 | 0.8882 | True | 31.786% | [openalex-u323102-large_width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u323102-large_width_at_1m.json) (gsv) |
| openalex / support_at_1024 / 323,102 | 0.8600 | 0.5612 | 0.7610 | False | 29.506% | [openalex-u323102-support_at_1024.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u323102-support_at_1024.json) (gsv) |
| openalex / support_at_2048 / 323,102 | 0.8135 | 0.6032 | 0.6988 | False | 34.131% | [openalex-u323102-support_at_2048.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u323102-support_at_2048.json) (gsv) |
| openalex / width_at_1m / 323,102 | 2.0353 | 0.6182 | 0.6453 | True | 32.559% | [openalex-u323102-width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u323102-width_at_1m.json) (gsv) |
| openalex / width_at_4m / 323,102 | 1.7371 | 0.5681 | 0.6829 | True | 34.656% | [openalex-u323102-width_at_4m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u323102-width_at_4m.json) (gsv) |
| openalex / support_at_1024 / 650,874 | 1.2143 | 0.5466 | 0.7439 | False | 37.029% | [openalex-u650874-support_at_1024.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u650874-support_at_1024.json) (gsv) |
| openalex / support_at_2048 / 650,874 | 0.6941 | 0.5363 | 0.7648 | False | 38.035% | [openalex-u650874-support_at_2048.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u650874-support_at_2048.json) (gsv) |
| openalex / width_at_1m / 650,874 | 1.8372 | 0.7184 | 0.6662 | True | 37.379% | [openalex-u650874-width_at_1m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u650874-width_at_1m.json) (gsv) |
| openalex / width_at_4m / 650,874 | 1.4643 | 0.4254 | 0.9230 | True | 43.597% | [openalex-u650874-width_at_4m.json](/data2/latent-basemap-research/universality-capacity-20261028/geometry/openalex-u650874-width_at_4m.json) (gsv) |

Per-point movement and neighbor-overlap distributions are retained. A lower aggregate residual does not certify every neighborhood. Independently repeated fits and draws are required to distinguish systematic architectural geometry from execution variation.
