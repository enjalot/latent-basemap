# Keeping lookup state resident makes the same maps cheaper to use

[Prospective design](resident-windows-plan.md) · [Full-population quality](global-window-full.md) · [Static index costs](full-window-lookup.md) · [Index updates](window-index-updates.md)

Resident lookup preserves every tested coordinate and lowers observed warm placement cost in both datasets. This is a memory/cost improvement for a fixed reusable map. It does not improve neighborhood quality or eliminate the source-anchor dependency. With canonical input vectors already available, singleton root/routing/local compute is about2.6–3.6ms; complete stored-source requests also include retrieval and preprocessing.

The three arms execute the same exact FP32 neighbor, tie, interpolation, routing and local placement operations. The root-resident arm keeps sorted 65,536-anchor vectors, IDs and norms on the GPU. The all-resident arm also keeps the 262,144-support pools for each of the16- and64-window layouts. No approximate search, fit, new graph or map version is introduced.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-resident-windows-v1.json). The complete new reservation was **1.044444 GPU-stage hours,5.222222 CPU-core hours and0.021GiB**. Timing observations are not fit/draw replication. Both original and tapered map versions undergo identity checks; performance uses only the original map, independently of the taper’s unresolved utility.

![Warm insertion cost for unchanged maps](figures/resident-windows-v1.svg)

## OpenAlex

All **1,000,000 references and5,120 queries** match retained canonical coordinates and owners bitwise for both root versions and both window counts. The two resident modes re-execute the full reference population. Uncached query outputs are independently executed; the uncached reference control is the retained canonical array. Singleton, reordered and duplicate-query checks pass. [Identity evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/resident-windows-v1/verification.json).

| Windows | Request rows | Uncached, ms | Root resident, ms | All resident, ms |
|---|---:|---:|---:|---:|
| 16 | 1 | 64.068 [63.269, 106.604] | 22.947 [22.650, 23.286] | 9.899 [9.607, 10.314] |
| 16 | 32 | 315.578 [311.659, 321.234] | 270.697 [268.576, 280.832] | 18.956 [18.612, 19.192] |
| 16 | 256 | 327.484 [326.652, 385.271] | 287.520 [285.401, 287.974] | 24.184 [23.594, 24.320] |
| 16 | 1,024 | 346.522 [346.006, 406.871] | 310.610 [306.615, 313.988] | 44.071 [43.188, 49.264] |
| 64 | 1 | 53.308 [53.285, 53.509] | 13.394 [12.056, 13.407] | 9.268 [9.059, 9.975] |
| 64 | 32 | 142.367 [134.579, 142.617] | 93.335 [92.241, 93.894] | 20.883 [20.258, 21.021] |
| 64 | 256 | 256.405 [254.363, 259.484] | 219.464 [218.680, 220.728] | 42.036 [41.798, 42.631] |
| 64 | 1,024 | 277.193 [276.349, 280.549] | 235.579 [234.316, 240.087] | 61.198 [60.370, 62.068] |

Each entry is **median [minimum, maximum] of three predeclared ordered observations**, not a confidence interval or production tail. Request time includes source retrieval/PCA/normalization, root lookup/interpolation, routing and native placement. The wrapper additionally spends6–310 microseconds on identity checks/dispatch across these observations. Component medians need not sum to the whole median.

| Windows / rows | All-resident source/PCA, ms | Root/interpolation | Local placement | Total compute |
|---|---:|---:|---:|---:|
| 16 / 1 | 6.901 [6.668, 7.220] | 1.863 [1.825, 1.910] | 1.092 [1.074, 1.140] | 2.985 [2.925, 3.081] |
| 16 / 1,024 | 13.914 [13.809, 16.671] | 7.712 [7.666, 7.804] | 22.190 [21.337, 24.711] | 30.043 [29.096, 32.424] |
| 64 / 1 | 6.679 [6.529, 6.972] | 1.639 [1.558, 1.904] | 0.935 [0.913, 1.050] | 2.580 [2.522, 2.990] |
| 64 / 1,024 | 13.998 [13.575, 14.188] | 7.680 [7.601, 7.741] | 39.259 [38.936, 39.851] | 47.001 [46.599, 47.656] |

The prototype’s module-entry-to-first-point time is **44.873s**. Context loading/cache preparation accounts for43.372s, including root cache preparation0.762s and local caches0.452s. Cold loading includes retained research verification state; it is not a minimal production server benchmark.

Lookup tensor payload is **0.188GiB for the root** and **1.694GiB for root plus both complete window layouts**. The measured CUDA allocation increase during cache construction is1.707GiB. Process peaks are2.177GiB CUDA allocated, 2.439GiB CUDA reserved and2.613GiB host RSS.

Both layouts and every cache remain resident even while the uncached/root-only arms run. Tensor payload supports the memory tradeoff; the measured peak is for the combined prototype, not an isolated peak for each arm. Encoder/PCA/model/host state is not included in lookup tensor payload.

[Every raw timing and component observation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/resident-windows-v1/performance.json) · [Conservative verification cost gate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/resident-windows-v1/verification-cost.json).

## MONET

All **1,000,000 references and5,120 queries** match retained canonical coordinates and owners bitwise for both root versions and both window counts. The two resident modes re-execute the full reference population. Uncached query outputs are independently executed; the uncached reference control is the retained canonical array. Singleton, reordered and duplicate-query checks pass. [Identity evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/resident-windows-v1/verification.json).

| Windows | Request rows | Uncached, ms | Root resident, ms | All resident, ms |
|---|---:|---:|---:|---:|
| 16 | 1 | 160.901 [160.046, 162.576] | 121.007 [120.940, 124.106] | 99.832 [98.885, 100.017] |
| 16 | 32 | 400.881 [396.835, 405.569] | 351.506 [351.485, 398.193] | 122.194 [115.940, 122.251] |
| 16 | 256 | 497.534 [433.588, 532.964] | 391.792 [390.034, 399.100] | 128.117 [126.990, 135.353] |
| 16 | 1,024 | 462.810 [459.165, 666.391] | 413.496 [410.702, 414.966] | 155.859 [153.050, 208.716] |
| 64 | 1 | 151.721 [144.159, 152.175] | 107.124 [102.937, 126.095] | 98.716 [97.936, 99.778] |
| 64 | 32 | 233.944 [233.789, 234.564] | 197.428 [194.742, 197.850] | 121.148 [120.505, 149.930] |
| 64 | 256 | 357.428 [356.886, 358.116] | 320.859 [317.751, 353.572] | 146.973 [142.596, 153.090] |
| 64 | 1,024 | 384.794 [381.637, 398.404] | 344.751 [338.734, 355.139] | 168.674 [167.642, 168.859] |

Each entry is **median [minimum, maximum] of three predeclared ordered observations**, not a confidence interval or production tail. Request time includes source retrieval/PCA/normalization, root lookup/interpolation, routing and native placement. The wrapper additionally spends6–310 microseconds on identity checks/dispatch across these observations. Component medians need not sum to the whole median.

| Windows / rows | All-resident source/PCA, ms | Root/interpolation | Local placement | Total compute |
|---|---:|---:|---:|---:|
| 16 / 1 | 96.259 [94.923, 96.363] | 1.997 [1.986, 2.009] | 1.611 [1.539, 1.906] | 3.640 [3.559, 3.947] |
| 16 / 1,024 | 117.804 [117.610, 180.621] | 7.800 [7.764, 7.830] | 27.382 [19.917, 29.942] | 35.233 [27.799, 37.758] |
| 64 / 1 | 94.784 [94.410, 95.249] | 1.997 [1.983, 2.003] | 1.472 [1.420, 2.962] | 3.511 [3.453, 4.979] |
| 64 / 1,024 | 119.126 [116.182, 119.178] | 7.815 [7.813, 7.816] | 41.556 [41.338, 43.274] | 49.435 [49.216, 51.155] |

The prototype’s module-entry-to-first-point time is **74.277s**. Context loading/cache preparation accounts for73.167s, including root cache preparation0.838s and local caches0.466s. Cold loading includes retained research verification state; it is not a minimal production server benchmark.

Lookup tensor payload is **0.188GiB for the root** and **1.694GiB for root plus both complete window layouts**. The measured CUDA allocation increase during cache construction is1.715GiB. Process peaks are2.186GiB CUDA allocated, 2.430GiB CUDA reserved and4.101GiB host RSS.

Both layouts and every cache remain resident even while the uncached/root-only arms run. Tensor payload supports the memory tradeoff; the measured peak is for the combined prototype, not an isolated peak for each arm. Encoder/PCA/model/host state is not included in lookup tensor payload.

[Every raw timing and component observation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/resident-windows-v1/performance.json) · [Conservative verification cost gate](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/resident-windows-v1/verification-cost.json).

**Validity:** exact neighbor qualification and complete coordinate/owner identity pass. **Mechanism:** moving immutable sorting/upload/norm state out of requests greatly reduces the observed lookup components. Three ordered observations are insufficient for an isolated causal timing ratio. **Utility:** a concrete memory/latency tradeoff; MONET’s source/PCA cost dominates the remaining singleton request. **Promotion:** not assessed.

Static coordinate-index lookup and update costs are reported separately. This experiment places new input vectors through a fixed window function; it does not rebuild a layout around each query. Its million-reference compatibility proof does not independently revalidate full-corpus outputs, and it does not resolve seam, coverage or teacher-approximation failures. The measured source/PCA component identifies where MONET time remains, but does not distinguish storage access, transformation and other preprocessing overhead within that component.
