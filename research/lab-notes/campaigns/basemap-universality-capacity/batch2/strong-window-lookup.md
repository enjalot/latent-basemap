# Coordinate lookup in the stronger window maps

[Design](strong-window-lookup-plan.md) · [Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-strong-window-lookup-v1.json) · [Whole-point insertion](finer-support.md) · [Accounting](resource-accounting.md)

H28 measures the cost of finding neighbors in already assigned chart coordinates. Existing 262k-support native 3D maps and their coordinates stay fixed. Both datasets compare 16 and 64 windows at one million clean references, with a separate four-million cell for 64 windows.

The index uses exact map-space distance and stable-ID ties. It performs no source-space retrieval or reranking. Calibration queries are absent from the reference pool; clicked-reference self-exclusion is outside this contract. Synthetic numerical fixtures and exhaustive eligible-window oracles for every represented owner precede timing.

Full new bounds: 1.650 CPU-core hours, zero GPU-stage hours and 0.019 GiB. The planned cache retirement waits for these consumers to close.

## OpenAlex

| Windows / references | Index build, s | 1 query, B15, ms | 1 query, B2000, ms | 1024 queries, B15, ms | 1024 queries, B2000, ms |
|---|---:|---:|---:|---:|---:|
| 16 / 1M | 0.239 | 0.044 | 0.598 | 25.850 | 661.438 |
| 64 / 1M | 0.221 | 0.039 | 0.610 | 25.398 | 666.285 |
| 64 / 4M | 1.007 | 0.041 | 0.649 | 26.167 | 735.513 |

Scientific status **complete**. [All raw ordered observations, load costs, complete dense-oracle checks and memory accounting](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/strong-window-lookup-v1/lookup.json).

Worker elapsed 17.02s; cumulative process peak RSS 0.582 GiB. Identity verification took 0.065s. These are separate from the warm timings above.

coarse16 archive/decompression: 0.034s, shared across that geometry’s population cells; compressed input 22.07 MiB.

fine64 archive/decompression: 0.135s, shared across that geometry’s population cells; compressed input 85.88 MiB.

## MONET

| Windows / references | Index build, s | 1 query, B15, ms | 1 query, B2000, ms | 1024 queries, B15, ms | 1024 queries, B2000, ms |
|---|---:|---:|---:|---:|---:|
| 16 / 1M | 0.241 | 0.044 | 0.591 | 24.567 | 664.470 |
| 64 / 1M | 0.222 | 0.039 | 0.575 | 23.847 | 674.019 |
| 64 / 4M | 0.966 | 0.043 | 0.584 | 26.555 | 728.549 |

Scientific status **complete**. [All raw ordered observations, load costs, complete dense-oracle checks and memory accounting](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/strong-window-lookup-v1/lookup.json).

Worker elapsed 17.02s; cumulative process peak RSS 0.585 GiB. Identity verification took 0.069s. These are separate from the warm timings above.

coarse16 archive/decompression: 0.032s, shared across that geometry’s population cells; compressed input 21.99 MiB.

fine64 archive/decompression: 0.121s, shared across that geometry’s population cells; compressed input 85.61 MiB.

The table reports medians of three ordered observations, not latency percentiles or independent scientific replications. The linked records retain batches 32 and 256 and budget 250 as well. Index build, archive loading, identity hashing, cumulative RSS and explicit array sizes have different scopes.

Validity: qualified exact coordinate ordering and unchanged inputs. Mechanism: indexing an existing geometry has a separate cost from placing an arrival. Utility: a measured prototype cost profile at the stated populations. Promotion: not assessed. The 4M cell has no matched strong16-window comparison because that cache was already retired. No full69.7M timing or memory extrapolation is asserted.

Source encoding, PCA, overview lookup, chart placement, rendering, network delivery and index updates are outside these lookup timings. [H24](finer-support.md) retains the separate whole-point insertion measurements.
