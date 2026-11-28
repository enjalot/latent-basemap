# Maintaining a fixed map as points arrive

[Design](window-index-updates-plan.md) · [Full-population static lookup](full-window-lookup.md) · [Scientific synthesis](window-synthesis.md)

H38 tests a one-million-point base index plus up to 512 previously placed arrivals. It compares a bounded coordinate buffer with rebuilding the full static index, in both datasets and both 16/64-window native 3D maps. Coordinates remain fixed; own-ID exclusion and stable-ID distance ties are part of this new request contract.

The first 512 of the existing calibration positions 4096:5120 become arrivals; the last 512 stay disjoint lookup requests. These roles were frozen before outcomes. Arrival coordinates were computed in the earlier map study, so append time excludes embedding, PCA, routing and placement.

[Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-window-index-updates-v1.json). Full new bounds: **1.650 CPU-core hours, no GPU time, 0.023 GiB**. [Actual charges](resource-accounting.md).

## OpenAlex

Scientific status **complete**. Full worker elapsed 43.68s; cumulative peak process RSS 0.388 GiB. This process includes both strategies, comparator arrays and dense oracles; its memory is not the size of an isolated serving index.

### 16 windows

Initial buffered-base construction, including sorted ID membership validation: **0.511s**. Frozen original coordinates and role hashes match H28. All source coordinate/ID/owner arrays remain unchanged.

| Cumulative arrivals | New rows | Append, ms | Comparison assembly, ms | Full rebuild, ms | Largest owner buffer |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 0.001 | 12.443 | 224.197 | 0 |
| 1 | 1 | 0.108 | 2.130 | 217.758 | 1 |
| 32 | 31 | 0.171 | 2.214 | 217.841 | 4 |
| 256 | 224 | 10.216 | 2.112 | 218.737 | 27 |
| 512 | 256 | 0.453 | 2.172 | 219.262 | 48 |

The zero-arrival append records an empty branch, not an update. Full rebuild excludes separately measured comparison-array assembly. Ordered update sizes differ; this is not an isolated marginal cost model.

| Arrivals | Budget | Buffered 1 query, ms | Rebuilt 1 query | Buffered 512 queries, ms | Rebuilt 512 queries |
|---|---:|---:|---:|---:|---:|
| 0 | 15 | 0.063 | 0.043 | 21.693 | 13.354 |
| 0 | 250 | 0.124 | 0.091 | 73.299 | 53.759 |
| 0 | 2000 | 0.831 | 0.621 | 466.779 | 336.169 |
| 1 | 15 | 0.059 | 0.041 | 21.389 | 13.131 |
| 1 | 250 | 0.117 | 0.090 | 73.758 | 53.249 |
| 1 | 2000 | 0.756 | 0.595 | 459.067 | 340.510 |
| 32 | 15 | 0.060 | 0.042 | 21.970 | 13.311 |
| 32 | 250 | 0.135 | 0.094 | 83.039 | 53.615 |
| 32 | 2000 | 0.834 | 0.849 | 461.327 | 333.222 |
| 256 | 15 | 0.061 | 0.042 | 22.272 | 13.261 |
| 256 | 250 | 0.174 | 0.109 | 75.312 | 53.795 |
| 256 | 2000 | 0.775 | 0.608 | 467.309 | 336.524 |
| 512 | 15 | 0.061 | 0.043 | 22.816 | 13.387 |
| 512 | 250 | 0.141 | 0.095 | 76.105 | 53.793 |
| 512 | 2000 | 0.782 | 0.598 | 467.695 | 337.461 |

Numbers are medians of exactly three ordered observations, with incomplete schedules marked explicitly. All batches, ordered timings, candidate counts, returned-arrival counts and output hashes are retained in the source report.

### 64 windows

Initial buffered-base construction, including sorted ID membership validation: **0.568s**. Frozen original coordinates and role hashes match H28. All source coordinate/ID/owner arrays remain unchanged.

| Cumulative arrivals | New rows | Append, ms | Comparison assembly, ms | Full rebuild, ms | Largest owner buffer |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 0.001 | 2.403 | 207.619 | 0 |
| 1 | 1 | 0.076 | 1.804 | 209.793 | 1 |
| 32 | 31 | 0.162 | 1.880 | 210.624 | 3 |
| 256 | 224 | 0.349 | 1.864 | 209.542 | 8 |
| 512 | 256 | 0.460 | 2.069 | 241.833 | 17 |

The zero-arrival append records an empty branch, not an update. Full rebuild excludes separately measured comparison-array assembly. Ordered update sizes differ; this is not an isolated marginal cost model.

| Arrivals | Budget | Buffered 1 query, ms | Rebuilt 1 query | Buffered 512 queries, ms | Rebuilt 512 queries |
|---|---:|---:|---:|---:|---:|
| 0 | 15 | 0.062 | 0.044 | 22.591 | 13.467 |
| 0 | 250 | 0.114 | 0.093 | 70.811 | 52.476 |
| 0 | 2000 | 0.751 | 0.605 | 457.666 | 341.795 |
| 1 | 15 | 0.060 | 0.046 | 21.673 | 13.312 |
| 1 | 250 | 0.116 | 0.089 | 71.231 | 52.212 |
| 1 | 2000 | 0.743 | 0.596 | 470.938 | 340.319 |
| 32 | 15 | 0.062 | 0.042 | 21.955 | 13.310 |
| 32 | 250 | 0.137 | 0.094 | 71.138 | 52.603 |
| 32 | 2000 | 0.761 | 0.615 | 459.698 | 344.316 |
| 256 | 15 | 0.063 | 0.044 | 22.087 | 13.321 |
| 256 | 250 | 0.135 | 0.096 | 72.345 | 52.350 |
| 256 | 2000 | 0.997 | 0.770 | 467.762 | 340.552 |
| 512 | 15 | 0.063 | 0.044 | 22.132 | 13.329 |
| 512 | 250 | 0.137 | 0.095 | 72.084 | 52.289 |
| 512 | 2000 | 0.779 | 0.603 | 457.319 | 342.504 |

Numbers are medians of exactly three ordered observations, with incomplete schedules marked explicitly. All batches, ordered timings, candidate counts, returned-arrival counts and output hashes are retained in the source report.

[Raw update costs, observations, all-owner dense checks and immutable coordinates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-index-updates-v1/updates.json). Missing or cost-limited snapshots: 0.

## MONET

Scientific status **complete**. Full worker elapsed 43.92s; cumulative peak process RSS 0.389 GiB. This process includes both strategies, comparator arrays and dense oracles; its memory is not the size of an isolated serving index.

### 16 windows

Initial buffered-base construction, including sorted ID membership validation: **0.527s**. Frozen original coordinates and role hashes match H28. All source coordinate/ID/owner arrays remain unchanged.

| Cumulative arrivals | New rows | Append, ms | Comparison assembly, ms | Full rebuild, ms | Largest owner buffer |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 0.001 | 3.064 | 223.259 | 0 |
| 1 | 1 | 0.122 | 2.160 | 215.930 | 1 |
| 32 | 31 | 0.163 | 2.091 | 214.966 | 5 |
| 256 | 224 | 0.414 | 2.213 | 215.857 | 30 |
| 512 | 256 | 0.471 | 2.113 | 218.629 | 52 |

The zero-arrival append records an empty branch, not an update. Full rebuild excludes separately measured comparison-array assembly. Ordered update sizes differ; this is not an isolated marginal cost model.

| Arrivals | Budget | Buffered 1 query, ms | Rebuilt 1 query | Buffered 512 queries, ms | Rebuilt 512 queries |
|---|---:|---:|---:|---:|---:|
| 0 | 15 | 0.058 | 0.040 | 21.403 | 13.005 |
| 0 | 250 | 0.109 | 0.080 | 72.719 | 53.185 |
| 0 | 2000 | 0.803 | 0.634 | 466.421 | 346.611 |
| 1 | 15 | 0.059 | 0.040 | 21.413 | 12.966 |
| 1 | 250 | 0.113 | 0.076 | 72.927 | 52.622 |
| 1 | 2000 | 0.828 | 0.641 | 466.069 | 341.036 |
| 32 | 15 | 0.060 | 0.041 | 22.442 | 13.743 |
| 32 | 250 | 0.112 | 0.076 | 72.546 | 51.921 |
| 32 | 2000 | 0.824 | 0.868 | 466.363 | 338.939 |
| 256 | 15 | 0.060 | 0.040 | 22.101 | 13.053 |
| 256 | 250 | 0.117 | 0.078 | 74.765 | 52.771 |
| 256 | 2000 | 0.841 | 0.638 | 466.927 | 341.682 |
| 512 | 15 | 0.060 | 0.041 | 22.654 | 13.047 |
| 512 | 250 | 0.128 | 0.089 | 75.974 | 53.026 |
| 512 | 2000 | 0.826 | 0.634 | 467.933 | 338.741 |

Numbers are medians of exactly three ordered observations, with incomplete schedules marked explicitly. All batches, ordered timings, candidate counts, returned-arrival counts and output hashes are retained in the source report.

### 64 windows

Initial buffered-base construction, including sorted ID membership validation: **0.461s**. Frozen original coordinates and role hashes match H28. All source coordinate/ID/owner arrays remain unchanged.

| Cumulative arrivals | New rows | Append, ms | Comparison assembly, ms | Full rebuild, ms | Largest owner buffer |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 0.000 | 2.327 | 204.286 | 0 |
| 1 | 1 | 0.098 | 2.196 | 203.273 | 1 |
| 32 | 31 | 0.159 | 2.198 | 203.682 | 3 |
| 256 | 224 | 0.383 | 2.218 | 203.654 | 12 |
| 512 | 256 | 0.410 | 1.907 | 201.976 | 18 |

The zero-arrival append records an empty branch, not an update. Full rebuild excludes separately measured comparison-array assembly. Ordered update sizes differ; this is not an isolated marginal cost model.

| Arrivals | Budget | Buffered 1 query, ms | Rebuilt 1 query | Buffered 512 queries, ms | Rebuilt 512 queries |
|---|---:|---:|---:|---:|---:|
| 0 | 15 | 0.055 | 0.039 | 21.450 | 13.079 |
| 0 | 250 | 0.106 | 0.080 | 71.000 | 52.254 |
| 0 | 2000 | 0.744 | 0.597 | 465.032 | 349.196 |
| 1 | 15 | 0.056 | 0.039 | 21.450 | 13.108 |
| 1 | 250 | 0.106 | 0.081 | 70.913 | 52.084 |
| 1 | 2000 | 0.753 | 0.596 | 463.324 | 349.137 |
| 32 | 15 | 0.057 | 0.038 | 21.781 | 13.141 |
| 32 | 250 | 0.109 | 0.083 | 71.461 | 52.126 |
| 32 | 2000 | 0.754 | 0.605 | 460.973 | 350.523 |
| 256 | 15 | 0.065 | 0.042 | 22.703 | 13.546 |
| 256 | 250 | 0.122 | 0.087 | 72.850 | 52.735 |
| 256 | 2000 | 0.805 | 0.608 | 486.393 | 364.878 |
| 512 | 15 | 0.059 | 0.039 | 22.042 | 13.133 |
| 512 | 250 | 0.128 | 0.090 | 71.798 | 51.589 |
| 512 | 2000 | 0.778 | 0.602 | 461.281 | 347.263 |

Numbers are medians of exactly three ordered observations, with incomplete schedules marked explicitly. All batches, ordered timings, candidate counts, returned-arrival counts and output hashes are retained in the source report.

[Raw update costs, observations, all-owner dense checks and immutable coordinates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-index-updates-v1/updates.json). Missing or cost-limited snapshots: 0.

**Validity:** numerical and identity checks precede timing. **Mechanism:** buffering separates cheap coordinate additions from rebuilding a large static index, at a potential per-query cost. **Utility:** the measured small-arrival request contract only. **Promotion:** not assessed.

This experiment adds no source-neighbor quality result. Exact coordinate search does not resolve crowding or seams. It excludes large buffers, deletion/replacement, concurrent mutation, durable restart, full-corpus index updates, encoding, placement, rendering and network costs. No threshold or population extrapolation is inferred.
