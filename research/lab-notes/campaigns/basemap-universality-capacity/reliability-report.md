# Can observable features identify unreliable queries?

Updated 2026-10-29T13:03:21.378863+00:00. [Campaign](README.md) · [Question report](report.md) · [Register](register.md) · [Resources](operations.md)

Ridge predictors use only 512 calibration labels and fixed feature sets. A separate 512-query calibration check and 4,096 dev queries are reported. Source-region geometry is calibration-defined. The table retains the half of dev queries with lowest predicted risk; the full 10/25/50/75/90/100% curves and conditional intervals are in the source. This is abstention ranking; no fallback success or complete query-service latency is claimed.

| Space / support / width | Features | Zero-recovery AUC | Retained-half B15 % | All-dev B15 % | Source |
|---|---|---:|---:|---:|---|
| monet / 1M / 1024 | combined | 0.688 | 11.992 | 8.757 | [monet-n1000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n1000000-w1024.json) (gsv) |
| monet / 1M / 1024 | map_only | 0.683 | 10.856 | 8.757 | [monet-n1000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n1000000-w1024.json) (gsv) |
| monet / 1M / 1024 | source_only | 0.530 | 9.792 | 8.757 | [monet-n1000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n1000000-w1024.json) (gsv) |
| monet / 1M / 2048 | combined | 0.729 | 14.053 | 9.915 | [monet-n1000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n1000000-w2048.json) (gsv) |
| monet / 1M / 2048 | map_only | 0.722 | 12.865 | 9.915 | [monet-n1000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n1000000-w2048.json) (gsv) |
| monet / 1M / 2048 | source_only | 0.526 | 11.185 | 9.915 | [monet-n1000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n1000000-w2048.json) (gsv) |
| monet / 4M / 1024 | combined | 0.647 | 11.924 | 8.817 | [monet-n4000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n4000000-w1024.json) (gsv) |
| monet / 4M / 1024 | map_only | 0.641 | 10.885 | 8.817 | [monet-n4000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n4000000-w1024.json) (gsv) |
| monet / 4M / 1024 | source_only | 0.545 | 10.355 | 8.817 | [monet-n4000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n4000000-w1024.json) (gsv) |
| monet / 4M / 2048 | combined | 0.645 | 13.838 | 10.405 | [monet-n4000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n4000000-w2048.json) (gsv) |
| monet / 4M / 2048 | map_only | 0.645 | 12.884 | 10.405 | [monet-n4000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n4000000-w2048.json) (gsv) |
| monet / 4M / 2048 | source_only | 0.537 | 12.161 | 10.405 | [monet-n4000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/monet-n4000000-w2048.json) (gsv) |
| openalex / 1M / 1024 | combined | 0.600 | 2.718 | 2.256 | [openalex-n1000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n1000000-w1024.json) (gsv) |
| openalex / 1M / 1024 | map_only | 0.599 | 2.695 | 2.256 | [openalex-n1000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n1000000-w1024.json) (gsv) |
| openalex / 1M / 1024 | source_only | 0.566 | 2.581 | 2.256 | [openalex-n1000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n1000000-w1024.json) (gsv) |
| openalex / 1M / 2048 | combined | 0.619 | 3.535 | 2.813 | [openalex-n1000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n1000000-w2048.json) (gsv) |
| openalex / 1M / 2048 | map_only | 0.626 | 3.613 | 2.813 | [openalex-n1000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n1000000-w2048.json) (gsv) |
| openalex / 1M / 2048 | source_only | 0.581 | 3.307 | 2.813 | [openalex-n1000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n1000000-w2048.json) (gsv) |
| openalex / 4M / 1024 | combined | 0.587 | 3.288 | 2.682 | [openalex-n4000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n4000000-w1024.json) (gsv) |
| openalex / 4M / 1024 | map_only | 0.575 | 3.161 | 2.682 | [openalex-n4000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n4000000-w1024.json) (gsv) |
| openalex / 4M / 1024 | source_only | 0.559 | 3.063 | 2.682 | [openalex-n4000000-w1024.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n4000000-w1024.json) (gsv) |
| openalex / 4M / 2048 | combined | 0.584 | 3.988 | 3.433 | [openalex-n4000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n4000000-w2048.json) (gsv) |
| openalex / 4M / 2048 | map_only | 0.578 | 3.933 | 3.433 | [openalex-n4000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n4000000-w2048.json) (gsv) |
| openalex / 4M / 2048 | source_only | 0.550 | 3.815 | 3.433 | [openalex-n4000000-w2048.json](/data2/latent-basemap-research/universality-capacity-20261028/reliability/openalex-n4000000-w2048.json) (gsv) |

![Quality versus retained-query coverage](figures/reliability-risk-coverage.svg)

A useful ordering still leaves the rejected queries unanswered. The next discriminating test would measure the full cost and quality of a specified fallback under a frozen policy, then test calibration transfer.
