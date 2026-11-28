# Do changes in capacity and support solve different queries?

Updated 2026-10-29T13:03:21.378863+00:00. [Campaign](README.md) · [Question report](report.md) · [Register](register.md) · [Resources](operations.md)

All four prospective width/support contrasts use the same 4,096 development queries and clean1M references at the full common horizon. This supplements paired mean quality with conditional error agreement. It does not estimate variation across independently fitted seeds or draws.

For each target, exact rank ties define an inclusion probability. Joint and union source recovery are reported as bounds over unspecified cross-map tie coupling; the bounds coincide for binary inclusions. A union uses two candidate lists, costing up to twice the listed per-map budget. It is a complementary-error diagnostic, not a cost-matched ensemble result.

| Space / contrast | Map-top15 overlap % | B15 recovery correlation | Both B15 zero % | Joint B250 recovery bounds % | Union B250 recovery bounds % | Source |
|---|---:|---:|---:|---|---|---|
| monet / support_at_1024 | 7.293 | 0.535 | 28.809 | 47.699–47.699 | 68.652–68.652 | [monet-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/error-agreement/monet-v1.json) (gsv) |
| monet / support_at_2048 | 9.609 | 0.600 | 26.807 | 51.118–51.118 | 70.550–70.550 | [monet-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/error-agreement/monet-v1.json) (gsv) |
| monet / width_at_1m | 8.921 | 0.599 | 29.932 | 49.858–49.858 | 67.772–67.772 | [monet-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/error-agreement/monet-v1.json) (gsv) |
| monet / width_at_4m | 9.505 | 0.592 | 27.271 | 50.944–50.944 | 69.445–69.445 | [monet-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/error-agreement/monet-v1.json) (gsv) |
| openalex / support_at_1024 | 1.833 | 0.406 | 60.156 | 14.788–14.788 | 36.740–36.740 | [openalex-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/error-agreement/openalex-v1.json) (gsv) |
| openalex / support_at_2048 | 2.456 | 0.423 | 55.371 | 17.735–17.735 | 39.523–39.523 | [openalex-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/error-agreement/openalex-v1.json) (gsv) |
| openalex / width_at_1m | 2.039 | 0.403 | 61.157 | 15.109–15.109 | 36.006–36.006 | [openalex-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/error-agreement/openalex-v1.json) (gsv) |
| openalex / width_at_4m | 2.852 | 0.420 | 55.078 | 18.495–18.495 | 39.176–39.176 | [openalex-v1.json](/data2/latent-basemap-research/universality-capacity-20261028/error-agreement/openalex-v1.json) (gsv) |

The source artifacts retain conditional family intervals, unique contributions in each direction, B2000, zero-event intersections and per-query arrays. Distinct errors could motivate a future ensemble or targeted fallback, but its complete cost and a frozen selection policy would need to be tested. Similar errors would motivate a shared-bottleneck investigation; they do not identify its cause by themselves.
