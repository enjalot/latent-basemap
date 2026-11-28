# H48 — The overview cutoff repair in complete window maps

[Prospective design](tapered-root-bulk-plan.md) · [Cutoff mechanism](root-cutoff-diagnostic.md) · [Window synthesis](window-synthesis.md)

The candidate changes only the frozen overview insertion rule: subtract the last selected anchor’s unnormalized weight, then normalize. Its original source support, fitted overview, nested routers and native3D teachers stay fixed. New overview coordinates can change routing, visible neighbors and which teacher supplies a local coordinate. This is a versioned map change; arrivals do not move existing points within either version.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-tapered-root-bulk-v1.json). Reserved new cost: **1.233 GPU-stage hours, 9.217 CPU-core hours, 0.111 GiB**. [Actual accounting](resource-accounting.md).

H48 changes the cost evidence after both H47 attempts stopped. It freezes three 20,000-row stream batches before timing and uses the slowest compute/I/O observations. The full projection still has the original 1,800-second bound; quality gates are unchanged. Every sampled output must match its subsequent full projection exactly.

Both full projections and all four source-quality comparisons complete. Broad recovery improves in MONET16/64 and OpenAlex64; OpenAlex16 and all tight effects remain unresolved. No cell establishes the original zero-recovery preservation guard. [Visibility and ranking diagnosis](root-routing-decomposition.md).

![Root repair quality, ownership and request costs](figures/tapered-root-bulk-v2.svg)

## OpenAlex

| Fixed stream offset | Mapping, seconds | Source/PCA, seconds |
|---|---:|---:|
| 0 | 1.228 | 0.643 |
| 480,000 | 1.202 | 0.633 |
| 980,000 | 1.254 | 1.067 |

The separate 1,024-row request took 0.572 seconds. The conservative bulk forecast is **478.7 seconds**, checked against the remaining 1,800-second execution bound after setup. [All timings, identities and owner counts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-bulk-v1/bulk-timing.json).

**Projection admission: admitted.** Forecast 478.7s versus 1754.9s remaining. [Cost gate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-bulk-v1/projection-cost.json).

Full projection completed in **145.3s**, with 34.6s source access and 58.4s mapping. All original root coordinates and all unchanged-owner native coordinates match exactly. Singleton, reversed, duplicated, reference and reload witnesses pass. Fallbacks: 0 queries, 0 references. [Projection and arrays](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-bulk-v1/projection.json).

| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Original 16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [Tapered 16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-bulk-v1/profile-16.json) | 6.868 | 32.572 | 51.315 | 54.004 | 64.896 |
| [Original 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/1000000-dense.json) | 7.129 | 28.001 | 39.473 | 50.195 | 44.434 |
| [Tapered 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-bulk-v1/profile-64.json) | 7.383 | 29.850 | 41.536 | 50.195 | 46.022 |

Linked profiles retain all budgets, tails, excluded/eligible-missed source mass, inverse budgets, source-distance excess, collisions, density and original source/overview cohorts. The source target denominator is never renormalized to visible points.

| New minus original | B15, pp [95% CI] | B250 | B2000 | Preservation guards |
|---|---|---|---|---|
| 16 windows | -0.156 [-0.443, +0.117] | +0.169 [-0.619, +0.977] | -0.326 [-1.322, +0.677] | B15: passed, B2000: not passed, B250: not passed, zero_B15: not passed |
| 64 windows | +0.254 [-0.150, +0.651] | +1.849 [+0.918, +2.780] | +2.064 [+0.970, +3.164] | B15: passed, B2000: passed, B250: passed, zero_B15: not passed |

Scientific comparison status: **complete**. [All cohorts, intervals and gates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-bulk-v1/contrasts.json).

| Windows | Queries changing owner, % | References changing owner, % | Mean root shift / RMS | Mean aligned detail shift / RMS | Change in overview disagreement |
|---|---:|---:|---:|---:|---:|
| 16 | 14.160 | 13.956 | 0.07240 | 0.08315 | -0.00136 |
| 64 | 26.953 | 26.612 | 0.07240 | 0.08465 | -0.00220 |

[Movement intervals and every frozen H44 boundary trace](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-bulk-v1/movement.json). Original training-only alignments define a shared display frame. Raw coordinates from unrelated local frames are never subtracted. These finite paths do not estimate natural-arrival frequencies or establish continuity.

| Windows | Rule | Request rows | Whole request median, ms |
|---|---|---:|---:|
| 16 | Original | 1 | 69.700 |
| 16 | Taper | 1 | 67.954 |
| 16 | Original | 1024 | 358.766 |
| 16 | Taper | 1024 | 358.531 |
| 64 | Original | 1 | 58.515 |
| 64 | Taper | 1 | 56.421 |
| 64 | Original | 1024 | 280.323 |
| 64 | Taper | 1024 | 279.636 |

[All request timings, cold setup, memory and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/tapered-root-bulk-v1/performance.json). Source/PCA, overview lookup, routing and one native placement are included. Encoding, indexing, rendering and network are excluded. Three alternating observations are not production latency tails or a causal speed ratio.

## MONET

| Fixed stream offset | Mapping, seconds | Source/PCA, seconds |
|---|---:|---:|
| 0 | 1.133 | 2.858 |
| 480,000 | 1.114 | 2.371 |
| 980,000 | 1.120 | 2.564 |

The separate 1,024-row request took 0.583 seconds. The conservative bulk forecast is **633.6 seconds**, checked against the remaining 1,800-second execution bound after setup. [All timings, identities and owner counts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-bulk-v1/bulk-timing.json).

**Projection admission: admitted.** Forecast 633.6s versus 1784.7s remaining. [Cost gate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-bulk-v1/projection-cost.json).

Full projection completed in **242.1s**, with 163.5s source access and 56.1s mapping. All original root coordinates and all unchanged-owner native coordinates match exactly. Singleton, reversed, duplicated, reference and reload witnesses pass. Fallbacks: 0 queries, 0 references. [Projection and arrays](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-bulk-v1/projection.json).

| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---:|---:|---:|---:|---:|
| [Original 16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [Tapered 16](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-bulk-v1/profile-16.json) | 14.811 | 59.121 | 73.294 | 27.441 | 77.090 |
| [Original 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/1000000-dense.json) | 14.668 | 52.689 | 62.585 | 27.637 | 64.382 |
| [Tapered 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-bulk-v1/profile-64.json) | 14.961 | 55.319 | 65.664 | 27.539 | 67.546 |

Linked profiles retain all budgets, tails, excluded/eligible-missed source mass, inverse budgets, source-distance excess, collisions, density and original source/overview cohorts. The source target denominator is never renormalized to visible points.

| New minus original | B15, pp [95% CI] | B250 | B2000 | Preservation guards |
|---|---|---|---|---|
| 16 windows | +0.046 [-0.391, +0.469] | +1.686 [+0.840, +2.624] | +1.979 [+1.029, +3.021] | B15: passed, B2000: passed, B250: passed, zero_B15: not passed |
| 64 windows | +0.293 [-0.221, +0.827] | +2.630 [+1.660, +3.613] | +3.079 [+2.018, +4.128] | B15: passed, B2000: passed, B250: passed, zero_B15: not passed |

Scientific comparison status: **complete**. [All cohorts, intervals and gates](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-bulk-v1/contrasts.json).

| Windows | Queries changing owner, % | References changing owner, % | Mean root shift / RMS | Mean aligned detail shift / RMS | Change in overview disagreement |
|---|---:|---:|---:|---:|---:|
| 16 | 11.230 | 10.973 | 0.05277 | 0.06777 | 0.00255 |
| 64 | 19.727 | 19.480 | 0.05277 | 0.06310 | 0.00072 |

[Movement intervals and every frozen H44 boundary trace](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-bulk-v1/movement.json). Original training-only alignments define a shared display frame. Raw coordinates from unrelated local frames are never subtracted. These finite paths do not estimate natural-arrival frequencies or establish continuity.

| Windows | Rule | Request rows | Whole request median, ms |
|---|---|---:|---:|
| 16 | Original | 1 | 164.128 |
| 16 | Taper | 1 | 166.214 |
| 16 | Original | 1024 | 482.858 |
| 16 | Taper | 1024 | 462.440 |
| 64 | Original | 1 | 151.851 |
| 64 | Taper | 1 | 151.040 |
| 64 | Original | 1024 | 383.590 |
| 64 | Taper | 1024 | 389.335 |

[All request timings, cold setup, memory and identity checks](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/tapered-root-bulk-v1/performance.json). Source/PCA, overview lookup, routing and one native placement are included. Encoding, indexing, rendering and network are excluded. Three alternating observations are not production latency tails or a causal speed ratio.

**Validity:** coordinate/rank controls must pass before interpreting a completed profile. **Mechanism:** cutoff weighting changes a root function and can change ownership; it does not enforce agreement between learned heads. **Utility:** original preservation gates and full movement/cost profiles, separately for each window count. **Promotion:** not assessed.

All quality intervals condition on the existing fits and exposed development families. A resource-limited cell stays unresolved. No confirmation, sealed reserve, fit/draw replication, transfer or full-population claim.
