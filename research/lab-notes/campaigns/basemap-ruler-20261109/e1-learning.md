# E1: the e-means centroids without tiles (OpenAlex)

**Question.** If the tiles go, does a centroid layer keep the tiles arm's topic retention and recover the broad recall the network has?

**Setup.**
- **Centroids.** D1's `emeans-5` centroids: 262,141 live centroids fitted on the 2M training rows.
- **Lookup.** Every arm finds a point's 15 nearest centroids by pq32 over all 262K, searched on the GPU. It then places the point with `micro_source10` against those 15 centroids' positions. There is no routing and no tile bounds.
- **Arms.** They differ only in where the centroids sit:

| Arm | Centroid positions |
| --- | --- |
| tiles | D1's swap cell in C1's 256 tiles, nearest-centroid routing (the comparison) |
| net2, net3 | each centroid vector projected through `UC_W2048_D2` or `UC_W2048_D3` |
| mean3 | mean `UC_W2048_D3` position of each centroid's training members (exact assignment) |
| refit2, refit3 | one global t-SNE of the centroids (2D or 3D), exact top-15 centroid graph, October cold recipe, initialized from net2 or net3 |

- **Scoring.** Each cell places the first 8M `proj_8m` references once; the 1M, 2M and 4M tiers are prefixes. Scores use the L0 instrument.
- **Seeds.** The tiles and refit arms have three seeds at 4M (42, 1042, 2042, with C1's 0.1 initialization jitter). Gates use the seed means. The net and mean arms are deterministic.
- **Check.** The tiles arm's 8M placement reproduces D1's 4M cell exactly (maximum difference 0.0).

**Result at 4M references.** Seed means are given where an arm has seeds.

| Arm | Topic retention | Top 0.1% | Top 1% | B15 | B2000 | R1% | R1% gain over tiles |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiles (3 seeds) | 75.9 (75.7, 76.2, 75.9) | 77.1 | 95.1 | 9.2 | 48.0 | 64.4 | |
| net2 | 74.7 [72.3, 77.3] | 73.6 | 92.0 | 8.95 | 43.6 | 71.7 | +7.3 |
| **net3** | **75.8** [73.3, 78.3] | 75.3 | 93.5 | 9.24 | 46.2 | **71.9** | **+7.5** |
| mean3 | 74.9 [72.4, 77.3] | 74.6 | 92.1 | 9.27 | 37.5 | 70.4 | +6.0 |
| refit2 (3 seeds) | 75.0 (75.5, 74.0, 75.5) | 76.0 | 94.6 | 8.9 | 50.2 | 68.7 | +4.3 |
| refit3 (3 seeds) | 75.1 (75.7, 74.9, 74.6) | 77.1 | 95.0 | 9.3 | 50.4 | 69.5 | +5.1 |
| `UC_W2048_D3` alone | 62.6 | 46.7 | 75.2 | 2.83 | 55.0 | 79.5 | |
| `UC_W2048_D2` alone | 48.8 | 33.8 | 65.5 | 1.22 | 49.4 | 78.9 | |
| exact frozen-support cell | 83.6 | 80.3 | 95.4 | 13.25 | 57.1 | 73.9 | |

**At all four reference counts** (topic retention / top 0.1% / B15 / R1%):

| Arm | 1M | 2M | 4M | 8M |
| --- | --- | --- | --- | --- |
| tiles | 75.9 / 68.5 / 12.7 / 60.2 | 76.3 / 73.6 / 11.1 / 62.5 | 75.5 / 77.1 / 9.2 / 64.4 | 74.8 / 78.9 / 7.0 / 65.6 |
| net2 | 67.5 / 56.6 / 10.3 / 68.1 | 71.8 / 66.6 / 9.9 / 70.2 | 74.7 / 73.6 / 8.9 / 71.7 | 73.7 / 77.4 / 7.0 / 73.0 |
| net3 | 70.9 / 60.6 / 11.0 / 68.4 | 73.8 / 69.0 / 10.4 / 70.4 | 75.8 / 75.3 / 9.2 / 71.9 | 74.8 / 78.8 / 7.4 / 73.2 |
| mean3 | 65.9 / 56.1 / 10.3 / 67.0 | 71.8 / 67.0 / 10.2 / 68.8 | 74.9 / 74.6 / 9.3 / 70.4 | 74.7 / 78.8 / 7.6 / 71.6 |
| refit2, seed 42 | 75.1 / 65.8 / 11.8 / 65.0 | 76.0 / 71.8 / 10.5 / 67.1 | 75.5 / 75.9 / 8.9 / 68.8 | 73.7 / 78.3 / 6.9 / 69.9 |
| refit3, seed 42 | 75.9 / 67.3 / 12.2 / 65.8 | 76.0 / 73.1 / 10.9 / 67.9 | 75.7 / 77.1 / 9.3 / 69.5 | 75.1 / 79.3 / 7.4 / 70.9 |
| `UC_W2048_D3` | 64.3 / 45.7 / 6.1 / 75.4 | 62.7 / 46.6 / 4.2 / 77.7 | 62.6 / 46.7 / 2.8 / 79.5 | 60.4 / 47.0 / 1.8 / 80.9 |
| exact frozen cell | 87.1 / 71.1 / 16.5 / 68.4 | 86.1 / 76.1 / 14.9 / 71.6 | 83.6 / 80.3 / 13.3 / 73.9 | 84.1 / 84.4 / 12.1 / 75.6 |

**Verdict: no arm passes.**
- Every arm without tiles keeps topic retention within 3 points of the tiles arm: −0.1 to −1.2 on the seed means.
- None reaches R1% 77. The best, net3, recovers 7.5 of the 15.1 points of R1% that the tiles arm loses to the network, reaching 71.9.
- Per the rule, E3 and E4 use the arm without tiles that has the highest topic retention: **net3**, a 3D arm. Its 75.8 is level with refit3's seed mean of 75.1 and within seed spread of it. net3 is also deterministic, needs no layout step and keeps the network's overview (below).

**Overview kept?** This compares a placed query's position with the same network's own position for it, in units of that network's 15-neighbor radius among the references. Refit layouts are first mapped onto the network frame by the similarity transform that best fits their centroids.

| Arm | Network | Median, 4M | Within 1 radius | Within 10 radii | Median, 8M |
| --- | --- | ---: | ---: | ---: | ---: |
| net3 | D3 | 5.0 | 2.6% | 71% | 6.3 |
| mean3 | D3 | 9.7 | 1.3% | 51% | 12.4 |
| net2 | D2 | 11.3 | 1.2% | 46% | 15.8 |
| refit3, seed 42 | D3 | 86 | 0% | 2.5% | 109 |
| refit2, seed 42 | D2 | 247 | 0% | 0.6% | 346 |

- **The net arms keep the network's overview.** A placed point lands a few neighborhoods from where the network alone puts it.
- **The refits do not.** A global t-SNE initialized from the network still rearranges the map beyond what any similarity transform undoes.
- So "the network plus a centroid file" does preserve the network's coordinates as the coarse frame. The centroid file moves each point within roughly its network neighborhood.

**Points per centroid without tiles** (net3; e-means 5 epochs on the same 2M training rows):

| Centroids | Training rows per centroid | 1M | 2M | 4M | 8M |
| --- | ---: | --- | --- | --- | --- |
| 65,536 | 31 | 73.6 (15 per centroid) | 74.1 (31) | 74.4 (61) | 72.0 (122) |
| 262,141 | 7.6 | 70.9 (3.8) | 73.8 (7.6) | 75.8 (15) | 74.8 (31) |
| 982,537 (17K of 1M empty) | 2.0 | 69.0 (1.0) | 71.9 (2.0) | 71.3 (4.1) | 71.3 (8.1) |

- **C1's tile pattern does not carry over.** Retention against references per centroid is flatter without tiles: 72.0 at 122 references per centroid, against 69 to 70 with tiles. It also peaks in the middle, at 15 to 60 references per centroid, instead of falling from the start.
- **Too few points also hurt.** Very few references per centroid (1 to 4) costs 4 to 7 points: a point's 15 nearest centroids then span too wide a region.
- **Training rows per centroid matters on its own.** The 1M-centroid fit has two training rows per centroid and is the worst at every reference count. At 100M a fit would see every row, so this table cannot separate the two counts. G5 reads it with that caveat.

**What changed our understanding.**
- **Dropping the tiles is free on topic retention and buys back half the lost broad recall.** It also removes the partition, the floorplan, routing and the per-tile layouts. What is left is a network, a centroid file and one search.
- **The centroid layer, not the network, carries the fine structure.** The network supplies the frame. Projecting centroids through it (net3) is as good as fitting a layout for them.
- **What still limits all arms is the code** (E2): with full vectors, net3 reaches 86.2 topic retention and 76.8 R1%.

**Cost.**
- About 28 CPU-core hours: placements of eight 8M cells and nine 4M cells, nine refit t-SNEs (2D 1.4 to 1.65 core-hours each, 3D about 3.4), scoring and the distance check.
- About 0.35 GPU-hours: searches, the exact centroid graphs, and the 1M-centroid e-means fit (101 s).
- The first global refit took 20 minutes on 8 threads, inside the plan's "well under an hour".

**Assets.**
- Cells: `gsv:/data2/latent-basemap-research/ruler-20261109/e/e1-*/` (`reference.npy` 8M or 4M rows, `query.npy`, `centroid-world.npy`, `cell.json`).
- Searches, labels and graphs: `e/e1-k{65536,262144,1000000}/`.
- Network-alone coordinates: `e/net-UC_W2048_D{2,3}/`. Distances: `e/e1-distance.json`.
- Scores: `l0/per-query/E_e1-*/`. Code: `experiments/ruler_20261109/e1.py`, `e1_tsne.py`, `e_cells.sh`, `e_report.py`.
