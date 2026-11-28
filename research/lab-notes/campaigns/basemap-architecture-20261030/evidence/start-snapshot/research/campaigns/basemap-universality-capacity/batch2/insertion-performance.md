# New-point insertion: complete pipeline cost

[Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-insertion-performance-v1.json) · [Atlas quality](hierarchy-atlas-report.md) · [Seams](seam-report.md)

The same frozen65,536-support atlas produces an overview and a named local-chart coordinate for each new point. This audit times source preparation, routing, exact anchor lookup, transfers and interpolation. It does not change the map or fit on arrivals.

Calibration roles are fixed before timing. Three repeated timings measure runtime variability, not scientific replication. The first request uses a fresh application worker; the operating-system page cache is uncontrolled. Encoder inference, map-neighbor retrieval, network transport and rendering are outside the measured path.

## openalex

First application request, including startup and support loading: **2.286 seconds**. Full FP32 support alone occupies **192.0 MiB**. [Raw timings, identities and state accounting](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/insertion-performance-v1.json).

| Arrival batch | Complete request, median [min, max] ms | Source/PCA ms | Both anchor searches ms | Routing + interpolation ms |
|---|---|---|---|---|
| 1 | 105.79 [65.51, 125.65] | 6.90 | 94.08 | 0.22 |
| 32 | 114.16 [103.27, 122.49] | 7.17 | 100.08 | 0.29 |
| 256 | 127.43 [122.39, 172.14] | 9.12 | 107.29 | 0.65 |
| 1,024 | 132.87 [132.67, 184.32] | 13.82 | 112.20 | 1.80 |

Component medians need not add to the median total. All original H1 calibration coordinates, reordered/mixed/singleton requests, reloaded chart states and old support coordinates are byte-identical. This establishes persistence for the tested frozen rule; it does not establish useful geometry or interactive latency at larger support.

Validity: numerical and identity checks passed. Mechanism: stage costs of the existing exhaustive implementation. Utility: measured complete placement cost in this shared-host run. Promotion: not assessed.

## monet

First application request, including startup and support loading: **13.432 seconds**. Full FP32 support alone occupies **192.0 MiB**. [Raw timings, identities and state accounting](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/insertion-performance-v1.json).

| Arrival batch | Complete request, median [min, max] ms | Source/PCA ms | Both anchor searches ms | Routing + interpolation ms |
|---|---|---|---|---|
| 1 | 170.67 [143.47, 280.62] | 90.37 | 75.21 | 0.24 |
| 32 | 202.34 [184.12, 205.91] | 89.37 | 96.87 | 0.30 |
| 256 | 188.97 [188.74, 278.93] | 91.82 | 92.10 | 0.64 |
| 1,024 | 206.36 [204.67, 404.35] | 100.18 | 99.60 | 1.68 |

Component medians need not add to the median total. All original H1 calibration coordinates, reordered/mixed/singleton requests, reloaded chart states and old support coordinates are byte-identical. This establishes persistence for the tested frozen rule; it does not establish useful geometry or interactive latency at larger support.

Validity: numerical and identity checks passed. Mechanism: stage costs of the existing exhaustive implementation. Utility: measured complete placement cost in this shared-host run. Promotion: not assessed.

## Remaining question

Hard-anchor arrival optimization is not executed by this timing audit. Its quality, arrival-batch dependence and old-coordinate behavior require a separate registered comparison selected using the fitted/unseen atlas evidence.
