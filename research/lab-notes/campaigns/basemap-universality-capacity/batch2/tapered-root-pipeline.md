# H47 — The overview cutoff repair in complete window maps

[Prospective design](tapered-root-pipeline-plan.md) · [Cutoff mechanism](root-cutoff-diagnostic.md) · [Window synthesis](window-synthesis.md)

The candidate changes only the frozen overview insertion rule: subtract the last selected anchor’s unnormalized weight, then normalize. Its original source support, fitted overview, nested routers and native3D teachers stay fixed. New overview coordinates can change routing, visible neighbors and which teacher supplies a local coordinate. This is a versioned map change; arrivals do not move existing points within either version.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-tapered-root-pipeline-v1.json). Reserved new cost: **1.122 GPU-stage hours, 8.661 CPU-core hours, 0.109 GiB**. [Actual accounting](resource-accounting.md).

H47 uses the original 1,024-query calibration forecast. A failed projection-cost gate leaves source quality, display movement and full request performance unresolved. [H48](tapered-root-bulk.md) separately tests representative stream-batch costs without changing this gate or numerical map.

## OpenAlex

**Projection admission: resource_limited.** Forecast 2342.2s versus 1793.8s remaining. [Cost gate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-pipeline-v1/projection-cost.json).

| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Original 16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| Tapered 16 | Pending / unresolved | — | — | — | — |
| [Original 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/1000000-dense.json) | 7.129 | 28.001 | 39.473 | 50.195 | 44.434 |
| Tapered 64 | Pending / unresolved | — | — | — | — |

Linked profiles retain all budgets, tails, excluded/eligible-missed source mass, inverse budgets, source-distance excess, collisions, density and original source/overview cohorts. The source target denominator is never renormalized to visible points.

| New minus original | B15, pp [95% CI] | B250 | B2000 | Preservation guards |
|---|---|---|---|---|

Scientific comparison status: **partial**. [All cohorts, intervals and gates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-pipeline-v1/contrasts.json).


[Movement intervals and every frozen H44 boundary trace](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-pipeline-v1/movement.json). Original training-only alignments define a shared display frame. Raw coordinates from unrelated local frames are never subtracted. These finite paths do not estimate natural-arrival frequencies or establish continuity.


[All request timings, cold setup, memory and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-pipeline-v1/performance.json). Source/PCA, overview lookup, routing and one native placement are included. Encoding, indexing, rendering and network are excluded. Three alternating observations are not production latency tails or a causal speed ratio.

## MONET

**Projection admission: resource_limited.** Forecast 2578.2s versus 1778.5s remaining. [Cost gate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-pipeline-v1/projection-cost.json).

| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Original 16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| Tapered 16 | Pending / unresolved | — | — | — | — |
| [Original 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/1000000-dense.json) | 14.668 | 52.689 | 62.585 | 27.637 | 64.382 |
| Tapered 64 | Pending / unresolved | — | — | — | — |

Linked profiles retain all budgets, tails, excluded/eligible-missed source mass, inverse budgets, source-distance excess, collisions, density and original source/overview cohorts. The source target denominator is never renormalized to visible points.

| New minus original | B15, pp [95% CI] | B250 | B2000 | Preservation guards |
|---|---|---|---|---|

Scientific comparison status: **partial**. [All cohorts, intervals and gates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-pipeline-v1/contrasts.json).


[Movement intervals and every frozen H44 boundary trace](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-pipeline-v1/movement.json). Original training-only alignments define a shared display frame. Raw coordinates from unrelated local frames are never subtracted. These finite paths do not estimate natural-arrival frequencies or establish continuity.


[All request timings, cold setup, memory and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-pipeline-v1/performance.json). Source/PCA, overview lookup, routing and one native placement are included. Encoding, indexing, rendering and network are excluded. Three alternating observations are not production latency tails or a causal speed ratio.

**Validity:** coordinate/rank controls must pass before interpreting a completed profile. **Mechanism:** cutoff weighting changes a root function and can change ownership; it does not enforce agreement between learned heads. **Utility:** original preservation gates and full movement/cost profiles, separately for each window count. **Promotion:** not assessed.

All quality intervals condition on the existing fits and exposed development families. A resource-limited cell stays unresolved. No confirmation, sealed reserve, fit/draw replication, transfer or full-population claim.
