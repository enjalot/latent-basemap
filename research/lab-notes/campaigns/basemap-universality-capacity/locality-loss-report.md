# Training-graph targets versus the coarse diagnostic panel

Updated 2026-10-29T13:03:21.417333+00:00. [Campaign](README.md) · [Loss/scale diagnostic](loss-diagnostic-report.md) · [Register](register.md)

Every comparison holds the first 256 fitted anchor identities fixed. The graph target is the actual selected 15-neighbor graph on the full support; the coarse target is the fixed 16,384-point panel. CPU FP32 projections and the unchanged UMAP kernel give both losses below. Full-support uniform negatives are also retained, but they do **not** reconstruct the adaptive, degree-weighted training event law.

| Model | Full-graph / coarse source-radius ratio | Wshort graph / coarse positive loss | Wlong graph / coarse positive loss | Source |
|---|---:|---|---|---|
| monet-A1000000-w1024-d2-s42 | 0.4883 | 0.3662 / 1.1685 | 0.3877 / 1.2876 | [monet-A1000000-w1024-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/monet-A1000000-w1024-d2-s42.json) (gsv) |
| monet-A1000000-w2048-d2-s42 | 0.4883 | 0.3654 / 1.1539 | 0.3627 / 1.2590 | [monet-A1000000-w2048-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/monet-A1000000-w2048-d2-s42.json) (gsv) |
| monet-A4000000-w1024-d16-s42 | 0.4147 | 0.3562 / 1.1330 | 0.3448 / 1.1603 | [monet-A4000000-w1024-d16-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/monet-A4000000-w1024-d16-s42.json) (gsv) |
| monet-A4000000-w1024-d2-s42 | 0.4147 | 0.3899 / 1.1025 | 0.4042 / 1.2185 | [monet-A4000000-w1024-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/monet-A4000000-w1024-d2-s42.json) (gsv) |
| monet-A4000000-w2048-d2-s42 | 0.4147 | 0.3908 / 1.1654 | 0.3612 / 1.2410 | [monet-A4000000-w2048-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/monet-A4000000-w2048-d2-s42.json) (gsv) |
| openalex-A1000000-w1024-d2-s42 | 0.7706 | 0.7270 / 1.5470 | 0.7542 / 1.7155 | [openalex-A1000000-w1024-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/openalex-A1000000-w1024-d2-s42.json) (gsv) |
| openalex-A1000000-w2048-d2-s42 | 0.7706 | 0.7596 / 1.6618 | 0.7592 / 1.7493 | [openalex-A1000000-w2048-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/openalex-A1000000-w2048-d2-s42.json) (gsv) |
| openalex-A4000000-w1024-d16-s42 | 0.7000 | 0.6404 / 1.5333 | 0.6361 / 1.6083 | [openalex-A4000000-w1024-d16-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/openalex-A4000000-w1024-d16-s42.json) (gsv) |
| openalex-A4000000-w1024-d2-s42 | 0.7000 | 0.7471 / 1.6190 | 0.7389 / 1.7935 | [openalex-A4000000-w1024-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/openalex-A4000000-w1024-d2-s42.json) (gsv) |
| openalex-A4000000-w2048-d2-s42 | 0.7000 | 0.7923 / 1.7308 | 0.7573 / 1.8267 | [openalex-A4000000-w2048-d2-s42.json](/data2/latent-basemap-research/universality-capacity-20261028/locality-loss/openalex-A4000000-w2048-d2-s42.json) (gsv) |

The linked records also apply the independently fitted calibration scalar, report negative losses, and quantify the CPU/GPU difference in the original coarse loss. A discrepancy between graph and coarse-panel losses identifies a target-definition limitation in the proxy; it does not invalidate correctly computed panel results. The registered potentially-unfinished trigger is unchanged. Actual-objective sampling and matched longer training would be separate experiments.

Architecture controls also hold the negative **policy** fixed, not the realized negative pairs: the sampler refreshes ranks from each learned map, so width or native dimension can change the sampled pairs through geometric feedback. A fixed-negative or fixed-window intervention is needed to isolate that pathway. No output-dimension result is interpreted as a theorem about pure geometric capacity.

## Source-graph structure and the effective positive recipe

These complete-graph summaries were recorded during qualified graph construction; they require no new fit or graph rebuild. Quantiles describe the fixed graph, with no independent support-draw uncertainty.

| Space | Training support | Directed fuzzy edges | Connected components | Outdegree p10 / median / p90 / p99 / max | Stored weight p10 / median / p90 |
|---|---:|---:|---:|---|---|
| monet | 1,000,000 | 25,183,998 | 4 | 16 / 21 / 39 / 68 / 255 | 0.0739 / 0.1829 / 0.7430 |
| monet | 4,000,000 | 102,980,826 | 6 | 16 / 22 / 41 / 73 / 295 | 0.0763 / 0.1826 / 0.7180 |
| openalex | 1,000,000 | 24,197,696 | 1 | 15 / 20 / 38 / 80 / 663 | 0.0855 / 0.1891 / 0.7333 |
| openalex | 4,000,000 | 98,376,376 | 7 | 15 / 20 / 39 / 87 / 1731 | 0.0854 / 0.1885 / 0.7202 |

The degree distribution concerns the symmetrized retained fuzzy-edge graph, so it differs from the directed 15-neighbor source list. Connected-component counts alone do not reveal component mass or establish widespread fragmentation. Those sizes were not retained in the original construction summary.

| Completed neural fit | Positive target | Observed edge sampling | Weighted sampling effective | With replacement |
|---|---|---|---|---|
| monet-A1000000-w1024-d2-s42 | binary | uniform | False | False |
| monet-A1000000-w2048-d2-s42 | binary | uniform | False | False |
| monet-A1000000-w4096-d2-s42 | binary | uniform | False | False |
| monet-A4000000-w1024-d16-s42 | binary | uniform | False | False |
| monet-A4000000-w1024-d2-s42 | binary | uniform | False | False |
| monet-A4000000-w2048-d2-s42 | binary | uniform | False | False |
| openalex-A1000000-w1024-d2-s42 | binary | uniform | False | False |
| openalex-A1000000-w2048-d2-s42 | binary | uniform | False | False |
| openalex-A1000000-w4096-d2-s42 | binary | uniform | False | False |
| openalex-A4000000-w1024-d16-s42 | binary | uniform | False | False |
| openalex-A4000000-w1024-d2-s42 | binary | uniform | False | False |
| openalex-A4000000-w2048-d2-s42 | binary | uniform | False | False |

For the binary/uniform neural recipe, stored fuzzy weights are neither positive probability targets nor fuzzy-weight-proportional sampling probabilities. They influence which edges survive graph construction, while uniform traversal of retained edges gives source nodes with more outgoing edges more positive appearances. The actual event/exposure audits remain necessary; a change in stored weight quantiles alone cannot explain a change through a weighted objective that was not run. Native UMAP has its own optimization/sampling recipe and is reported separately.

- [fuzzy.json](/data/latent-basemap/sandbox/universality-capacity-20261028/graphs/monet-A-1000000-v3/fuzzy.json) (gsv)
- [fuzzy.json](/data/latent-basemap/sandbox/universality-capacity-20261028/graphs/monet-A-4000000-v4/fuzzy.json) (gsv)
- [fuzzy.json](/data/latent-basemap/sandbox/universality-capacity-20261028/graphs/openalex-A-1000000/fuzzy.json) (gsv)
- [fuzzy.json](/data/latent-basemap/sandbox/universality-capacity-20261028/graphs/openalex-A-4000000-v4/fuzzy.json) (gsv)
