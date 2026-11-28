# Static coordinate lookup at the full population

[Design](full-window-lookup-plan.md) · [Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-full-window-lookup-v1.json) · [Four-million timings](strong-window-lookup.md) · [Full-population quality](finer-full-population.md)

H36 measures exact coordinate lookup in the existing 64-window native 3D maps at all 6,275,644 clean OpenAlex and 69,722,800 clean MONET references. The same 1,024 calibration queries remain disjoint from references. Lookup follows a fixed assigned window and uses explicit float64 distances with stable-ID ties. It creates no new layout and performs no source-space reranking.

The original full coordinates were retained only as hashes. Each dataset therefore needs a newly charged reconstruction of the exact frozen map. Complete coordinate, owner, source-stream and reference-ID hashes must equal H27 before any index measurement. Additional retained-prefix and query checks must also match. This is a dependency reconstruction, not another scientific fit or query draw.

Registered full bounds: **3.178 GPU-stage hours, 15.956 CPU-core hours and 0.015 GiB**. The whole stage, including CPU index work, is charged because full coordinates remain in ordinary RAM. [Actual charges](resource-accounting.md).

![Static index construction and measured lookup through the full populations](figures/full-window-index-cost-v1.svg)

[Figure source values and exact inputs](figures/full-window-index-cost-v1.sources.json). Error bars show the observed range of three ordered timings, not confidence intervals.

## OpenAlex

Scientific status: **complete**, 6,275,644 references. Index construction: **1.464 seconds**.

| Output budget | 1 query, ms | 32 queries, ms | 256 queries, ms | 1,024 queries, ms |
|---|---:|---:|---:|---:|
| 15 | 0.040 | 0.824 | 5.852 | 23.114 |
| 250 | 0.075 | 2.701 | 24.361 | 104.059 |
| 2,000 | 0.569 | 20.824 | 179.520 | 687.705 |

New dependency reconstruction: 66.03s source/PCA reading and 193.62s mapping kernel; total reconstruction elapsed 320.99s. Dense index qualification took 3.18s. The whole worker elapsed 332.27s. These costs are separate from warm lookup.

Current process RSS before/after index: **1.936 → 2.168 GiB**. Cumulative process peak, including reconstruction: **3.044 GiB**. The difference is not isolated index allocation.

| Explicit payload | GiB |
|---|---:|
| index_float64_coordinates | 0.1403 |
| input_float32_coordinates | 0.0701 |
| owner_array | 0.0058 |
| owner_partition_positions | 0.0468 |
| reference_ids | 0.0468 |
| tree_data | 0.1403 |
| tree_indices | 0.0468 |

Payloads include intentional index copies, may alias other inputs and omit tree nodes, Python objects and allocator overhead. They must not be summed and called total process memory.

[All ordered observations, candidate counts, output hashes, memory and 64-owner dense oracles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-lookup-v1/lookup.json) · [Exact reconstruction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/full-window-lookup-v1/reconstruction.json) · [Unchanged source-quality profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-full-population-v1/6275644-d3-current.json)

## MONET

Scientific status: **complete**, 69,722,800 references. Index construction: **21.671 seconds**.

| Output budget | 1 query, ms | 32 queries, ms | 256 queries, ms | 1,024 queries, ms |
|---|---:|---:|---:|---:|
| 15 | 0.067 | 0.829 | 5.969 | 26.413 |
| 250 | 0.086 | 3.420 | 28.032 | 109.210 |
| 2,000 | 0.541 | 22.346 | 183.839 | 742.882 |

New dependency reconstruction: 1156.90s source/PCA reading and 2099.94s mapping kernel; total reconstruction elapsed 3480.40s. Dense index qualification took 44.04s. The whole worker elapsed 3552.60s. These costs are separate from warm lookup.

Current process RSS before/after index: **2.266 → 7.341 GiB**. Cumulative process peak, including reconstruction: **8.155 GiB**. The difference is not isolated index allocation.

| Explicit payload | GiB |
|---|---:|
| index_float64_coordinates | 1.5584 |
| input_float32_coordinates | 0.7792 |
| owner_array | 0.0649 |
| owner_partition_positions | 0.5195 |
| reference_ids | 0.5195 |
| tree_data | 1.5584 |
| tree_indices | 0.5195 |

Payloads include intentional index copies, may alias other inputs and omit tree nodes, Python objects and allocator overhead. They must not be summed and called total process memory.

[All ordered observations, candidate counts, output hashes, memory and 64-owner dense oracles](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-lookup-v1/lookup.json) · [Exact reconstruction](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/full-window-lookup-v1/reconstruction.json) · [Unchanged source-quality profile](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-full-population-v1/69722800-d3-current.json)

**Validity:** exact reconstruction and exhaustive eligible-window numerical oracles are required before timing. **Mechanism:** index lookup has a different scaling cost from source-space placement. **Utility:** measured prototype cost for this static contract. **Promotion:** not assessed.

Three ordered observations yield medians, not latency confidence intervals or production tails. Encoding, new-point insertion, rendering, network delivery, clicked-reference exclusion and incremental updates are outside these warm timings. The full quality, tails, coverage, density and movement profile remains the linked H27 evidence; lookup speed does not repair weak source-neighbor recovery.
