# Gate G3: Part C report

Part C ran from November 11, 12:24 PM ET, to November 12, about 1:45 AM ET. C1's stop rule tripped, so C2 (MONET) and C3 (centroids on the global map) were not run. C0, C1 and C4 are complete. Pages: `c0-learning.md`, `c1-learning.md`, `c4-learning.md`.

## Results

**C0, routing unseen points.** October's rule was a majority of the 15 nearest training anchors' tiles. Part C sends a point to the tile of its nearest centroid by pq32.
- **Agreement with the saved tiles** for the L2 262K cell: 84.0% of the 4M references and 74.0% of the queries.
- **Cost of routing:** it drops the L2 cell from 84.2 to 78.2 topic retention, from 83.6 to 82.1 top 0.1%, and from 12.72 to 11.83 B15.
- **October's majority vote scores lower** on all three: 75.8 / 77.0 / 9.33.

**C1, centroid layer built from training rows only: stop.**

| Cell | Topic ret. 4M [95%] | Top 0.1% | Top 1% | B15 | R1% | Topic ret. 1M → 8M | Request |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 16K | 66.6 [64.0, 69.2] | 63.9 | 90.9 | 3.71 | 63.6 | 71.1 → 65.1 | 1.6 MB |
| 65K | 72.1 [69.5, 74.6] | 73.0 | 94.0 | 6.62 | 65.4 | 73.0 → 69.6 | 4.1 MB |
| 262K | **74.96** [72.5, 77.6] | 75.1 | 94.4 | 8.42 | 65.3 | 76.3 → 73.1 | 13.9 MB |
| 1M | 73.5 [70.9, 75.8] | 73.3 | 93.2 | 8.81 | 64.4 | 74.7 → 72.6 | 50.8 MB |
| Frozen-support, exact vectors | 83.6 | 80.3 | n/a | 13.25 | 73.9 | 87.1 → 84.1 | n/a |
| `UC_W2048_D3` | 62.6 | 46.7 | 75.2 | 2.83 | 79.5 | 64.3 → 60.4 | 50.4 MB |

- **The stop.** The rule is under 75% stops, 75 to 81 is a gap, and ≥81 with top 0.1% ≥78 passes. 262K at 4M measures 74.96, and three layout seeds give 74.3 to 75.2 (mean 74.6), so it stops by 0.04 points. That is far inside the seed noise.
- **Growth.** At 262K, retention falls 3.2 points from 1M to 8M, against the 3-point limit. At 1M centroids it falls 2.1 points. More centroids raise B15 slightly but not topic retention, as in L2.
- **Points per centroid.** At 8M, the 16K cell has 487 points per centroid, about the 100M ratio. A ratio is not a population: 8M OpenAlex abstracts are not a 100M mixed corpus.

**C2, MONET: not run** (C1 stop). Training rows, the parent map and pq32 were prepared and checked. The frozen-PCA digest passed on all 2M training rows, and there is no overlap with the 4M references or the dev queries.

**C3, no-tile arms: not run** (C1 stop).

**C4, width against retention.** The width-4096 fit ran to completion: 650,874 updates, 10.16 GPU-stage hours, 188.9 MB export. On R1's instrument, topic retention at 4M is 62.1 [59.6, 64.7] against 60.8 [58.4, 63.3] for width 2048, a gain of +1.2. That is under the 4-point bar, so no MONET fit. At 1M, 2M and 6.28M the gains are +3.5, +2.2 and +4.0, all with overlapping intervals. B15 rises by under 1 point at every tier.

## What Part C says

- **About 9 of L2's points of topic retention came from fitting on the references.** Routing explains 6 points (C0). Building the partition and centroids from training rows explains the rest (C1). The layer still keeps 12 points more topic retention than the network, and 28 points more top-0.1% share, at a quarter of the bytes.
- **The layer loses to the network on R1%** (65 against 80) at every size. The tile partition is what limits it, and C3 was the test that would have said whether dropping tiles fixes it.
- **Width is not the lever for the network.** Doubling it buys about 1 point at 4M for 3.7 times the bytes.
- **The centroids themselves can be fitted globally** (Part D1). e-means on all training rows at once, swapped into C1's tiles, scores 75.6 topic retention, 77.2 top 0.1% and 9.24 B15 at 262K, the best 262K cell. On those numbers the C1 stop would not have tripped. That result came after the gate, from a different fitter.

## Forecast for a 100M MiniLM build of network plus centroid layer

All figures are measured in this campaign and scaled linearly.
- **Centroid count.** A centroid budget is a design choice, so two sizes are shown: 262K centroids, as in C1, and 2^21 centroids, about 48 points per centroid at 100M.
- **Placement assumption.** Insertion assumes C1's per-point cost of `micro_source10` with 15 neighbors, which does not depend on the centroid count.

| Stage | Measured on | 262K centroids at 100M | 2^21 centroids at 100M |
| --- | --- | ---: | ---: |
| Cluster, global e-means, 3 epochs, GPU | D2 on 100M MiniLM rows | 0.21 GPU-h | 0.74 GPU-h |
| Cluster, per-tile Lloyd, CPU (alternative) | C1 at 2M rows, scaled by rows × centroids per tile | about 7 core-h | about 58 core-h |
| Lay out the centroids (cold October t-SNE per tile) | C1: 0.41 core-h per 262K | 0.4 core-h | 3.3 core-h |
| Route: nearest centroid over all centroids, pq32 decoded, GPU | D1 swap cells: 12.6 s per million points at 262K | 0.35 GPU-h | 2.8 GPU-h |
| Route on CPU (alternative) | C0: about 5 core-h per million at 262K | about 500 core-h | about 4,000 core-h |
| Place: `micro_source10` in the routed tile | C1 262K: 1,109 s for 8M on 8 threads | 31 core-h | 31 core-h |
| Network: `UC_W2048_D3`-type fit and projection | universality-capacity fits (2.87 GPU-h at 4M; projection about 13 CPU-min per 4M) | about 3 GPU-h plus 5 core-h | same |
| **Bytes per request** (pq32 code and float64 x, y per centroid, 0.8 MB codebook, tile bounds) | measured request sizes | 13.9 MB | 106 MB |

With routing on the GPU, the build is about 4 GPU-hours and 37 core-hours at 262K centroids, or about 7 GPU-hours and 40 core-hours at 2^21. Placement is the only stage whose cost grows with the number of points on the CPU. The routing search is the one that grows with points times centroids, so it must run on the GPU. The per-point placement cost is the October figure on 768-d OpenAlex, not measured on 384-d MiniLM.

**Decision for the owner.** Whether to plan the 100M build, and with or without tiles. With tiles, the measured layer at 262K is 75 to 76% topic retention against the network's 62%, at 65% R1% against 80%. Without tiles is untested, because C3 did not run. If you want that tested before deciding, C3 can run on D1's e-means 262K centroids at 4M in about 2 CPU-hours.

## Resources used in Part C

- **GPU:** 10.16 hours (C4), plus about 0.15 hours (the C1 1M search), under the 13-hour ceiling.
- **CPU:** about 50 core-hours, under the 200-hour ceiling. That is summed from the systemd units: C0 and the first queue 10.8, the C1 cells 21.6, seeds 1.4, the 1M build 2.4, the C4 trainer's host side 10.1, C4 scoring 0.7, C2 preparation, contexts and scoring about 0.8, and the 1M placement about 2.
- **Storage:** about 17 GiB of new outputs, under the 60 GiB ceiling: `c/` 11 GiB, the overflow `c/` 4.6 GiB, `w4/` 1.7 GiB and the C4 tail coordinates.
- **Disk floor breaches.** From the evening of November 11, /data2 fell below its 60 GiB floor because of another session's downloads in `/data2/trajectories`, which grew from 228 to 244+ GiB. Ruler writes were paused twice. Two rebuildable caches were deleted, after a check that they were duplicates or rebuildable. The last cells were written to `gsv:/data/latent-basemap/ruler-20261109-overflow/` with symlinks, recorded in `c/DELETIONS.txt`.
