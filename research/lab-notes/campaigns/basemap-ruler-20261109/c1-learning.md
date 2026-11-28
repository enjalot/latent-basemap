# C1: a centroid layer built from training rows only, with unseen points inserted

**Question.** L2's k-means cells were fitted inside a partition and layout that had already seen the 4M references. Does a centroid layer built only from training rows still hold its detail when every reference and query is unseen, and does it hold as the reference count grows to 8M?

**Setup.**
- **Built from the 2M training rows only.** That means the frozen-support cell's 256-tile partition (`scale2m-N2-metis256-s42`), pq32 fitted on training rows, per-tile spherical k-means (15 Lloyd steps) at 16K, 65K and 262K centroids allocated as in L2, and the cold October layout packed into that floorplan.
- **Row checks.** By row id, `train_2m` is a prefix of `train_4m` and shares no row with `proj_8m`, the dev queries or the protected registry.
- **Insertion.** The 4,096 dev queries and the first 1M, 2M, 4M and 8M of `proj_8m` are routed with C0's `nearest` rule: the tile of the nearest centroid by pq32 over all centroids. They are then placed with `micro_source10` against that tile's centroids, and scored on the L0 instrument.
- **1M-centroid cell.** It ran after C4, with the global search on the GPU (512 s for 8M points), because a CPU search over 1M centroids would cost about 150 core-hours. Its layout took 1.95 CPU-core hours.

**Result** (topic retention / inside true top 0.1% / B15 / R1%):

| Cell | 1M | 2M | 4M | 8M |
| --- | --- | --- | --- | --- |
| C1 16K | 71.1 / 62.4 / 8.50 / 59.8 | 69.2 / 63.3 / 5.88 / 62.0 | 66.6 / 63.9 / 3.71 / 63.6 | 65.1 / 63.9 / 2.39 / 64.8 |
| C1 65K | 73.0 / 67.6 / 11.78 / 61.3 | 73.4 / 71.4 / 9.06 / 63.5 | 72.1 / 73.0 / 6.62 / 65.4 | 69.6 / 73.8 / 4.47 / 66.4 |
| C1 262K | 76.3 / 66.5 / 12.12 / 61.4 | 75.6 / 71.6 / 10.38 / 63.7 | **74.96** / 75.1 / 8.42 / 65.3 | 73.1 / 77.1 / 6.28 / 66.7 |
| C1 1M | 74.7 / 64.4 / 11.84 / 60.4 | 74.0 / 69.4 / 10.33 / 62.6 | 73.5 / 73.3 / 8.81 / 64.4 | 72.6 / 76.4 / 7.32 / 66.0 |
| Frozen-support, exact vectors | 87.1 / 71.1 / 16.46 / 68.4 | 86.1 / 76.1 / 14.91 / 71.6 | 83.6 / 80.3 / 13.25 / 73.9 | 84.1 / 84.4 / 12.13 / 75.6 |
| `UC_W2048_D3` | 64.3 / 45.8 / 6.06 / 75.4 | 62.7 / 46.6 / 4.16 / 77.7 | 62.6 / 46.7 / 2.83 / 79.5 | 60.4 / 47.0 / 1.78 / 80.9 |

At 4M, the top-1% share is 94.0 for 65K and 94.4 for 262K, against 75.2 for the network. B2000 is 47.4 and 47.7, against 55.0. The topic-retention interval for 262K at 4M is [72.5, 77.6].

**Three layout seeds, 262K at 4M** (L2's seeded initialization, 10% noise): topic retention 74.4, 75.2 and 74.3 (mean 74.6). Top 0.1% is 75.0 to 75.2, B15 8.41 to 8.48, and R1% 65.3 to 65.4. The spread is again about 1 point of retention and under 0.1 of B15.

**Verdict: stop.** The rule is topic retention ≥81% and top-0.1% ≥78% at 262K and 4M to pass, and below 75% to stop. The cell measures 74.96, and the seed mean is 74.6. The growth check also fails narrowly: topic retention falls 3.2 points from 1M to 8M, over the 3-point limit. C2 and C3 were not run.

**Centroids against references.**

| Centroids | Refs per centroid at 1M | 2M | 4M | 8M |
| --- | ---: | ---: | ---: | ---: |
| 16,442 | 61 | 122 | 243 | 487 |
| 65,538 | 15 | 31 | 61 | 122 |
| 262,151 | 3.8 | 7.6 | 15 | 31 |
| 999,971 | 1.0 | 2.0 | 4.0 | 8.0 |

The 16K cell at 8M has about the 100M build's ratio of points to centroids. A ratio is not a population: 8M OpenAlex abstracts are not a 100M mixed corpus, and the 16K cell's 66% retention is not a forecast for 100M.

**What changed our understanding.**
- **About 9 points of L2's topic retention came from fitting on the references.** The same k-means 262K budget gives 84.2 in L2, where the 512-tile partition, the centroids and the layout were all fitted on the 4M references, and 75.0 here with 256 tiles and training rows only. The two differ in tile count too, so the 9 points are not all due to the references being unseen. Against the exact frozen-support cell on the same partition, the gap is 8.6 points of topic retention, 5.2 of top 0.1% and 4.8 of B15.
- **The layer still beats the network on everything except R1%.** At 4M, 262K centroids (13.9 MB) give +12.4 [9.3, 15.2] points of topic retention over `UC_W2048_D3`, +28 points of top-0.1% share and three times its B15.
- **B15 falls as references grow; top-0.1% share rises.** At 262K, B15 halves from 12.1 at 1M to 6.3 at 8M, while top-0.1% rises from 66 to 77. More references per centroid means each placement's exact neighbors are harder to keep, while landing in the right neighborhood gets easier.
- **R1% is set by the training-row partition.** It is 61 to 67 in every C1 cell, against 68 to 76 for the exact-vector cell on the same tiles and 75 to 81 for the network.

**Cost.** k-means took 1 to 2 minutes per cell. Layout took 0.3 CPU-hours at 262K. The global pq32 search dominated: 4,029 s for 8M references at 262K centroids, sharing the CPU with C4, about 5 core-hours per million points. Placement took 6 to 18 minutes. The request is 1.6 MB at 16K, 4.1 MB at 65K and 13.9 MB at 262K. The /data2 floor was breached by another session's downloads on November 11, so the seed cells were paused from 4:20 to 8:22 PM and resumed with no loss.

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/c/c1-k{16384,65536,262144}{,-nearest}/` and `c1-k262144-j{42,1042,2042}{,-nearest}/` (`kept.npz`, `top15-reference-8000000.npy`, `reference.npy`, `query.npy`, `cell.json`). Scores are in `l0/per-query/C_c1-*/` and `l0/l0-scores.csv`. Code: `experiments/ruler_20261109/c_layer.py`.
