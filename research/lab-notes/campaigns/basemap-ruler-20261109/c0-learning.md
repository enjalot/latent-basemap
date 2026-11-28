# C0: routing unseen points to a tile

**Question.** L2 read every point's tile from the saved October partition. What does routing cost when a point has only its own vector and what a request ships?

**October's rule.** The frozen-support cell (`scale2m-N2-metis256-s42`, `scale_atlas.py`) gave each inserted point the tile held by most of its 15 exact nearest training anchors. Ties went to the group of the nearest anchor (`vote_owner`). The 4M partition that L2 used (`support4m-reference4m-direct512`) routes each point's parent `micro_source10` position through the floorplan rectangles. That position was itself built from exact training anchors. Neither rule uses only shipped data, because both need the training rows.

**Rules scored.** Both rules use the L2 cell's 262,139 k-means centroids and their pq32 codes, searched exhaustively over all centroids by decoded inner product.
- **nearest:** the tile of the nearest centroid. This is the Part C rule.
- **majority:** the tile held by most of the 15 nearest centroids, with October's tie rule. This is October's rule with centroids standing in for the training anchors.

| Routing (L2 kmeans 262K, 4M references) | Tile agrees with saved, references | Tile agrees with saved, queries | Topic retention | Field retention | Inside true top 0.1% | Inside true top 1% | B15 | B2000 | R1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| saved tiles (L2) | 100% | 100% | 84.2 | 93.6 | 83.6 | 96.9 | 12.72 | 58.1 | 72.8 |
| nearest | 84.0% | 74.0% | 78.2 [75.9, 80.8] | 92.6 | 82.1 | 96.6 | 11.83 | 51.7 | 66.1 |
| majority | 73.6% | 72.7% | 75.8 [73.2, 78.4] | 91.2 | 77.0 | 95.4 | 9.33 | 49.2 | 66.4 |
| `UC_W2048_D3` | | | 62.6 | 88.8 | 46.7 | 75.2 | 2.83 | 55.0 | 79.5 |

The saved tile is among the tiles of the 15 nearest centroids for 98.8% of references and 97.5% of queries.

**What changed our understanding.**
- **Routing alone costs 6 points of topic retention** (84.2 to 78.2), about six times the seed spread. The tolerance measures barely move: top 0.1% drops 1.5 points and B15 drops 0.9.
- **The broad measures take the hit.** B2000 falls 6.4 points, from above the network to below it. R1% falls from 72.8 to 66.1, now 13 points under the network. A point routed to the wrong tile still finds close neighbors, but in the wrong place on the floorplan.
- **The nearest centroid beats October's majority vote** on every measure. Unlike training anchors, the 15 nearest centroids spread across several tiles, so the vote often goes to a tile other than the one the point is closest to.
- **Part C uses `nearest`.** L2's numbers flattered the layer by the cost of routing. C1 runs with routing in place, so it pays this cost from the start.

**Cost.** The exhaustive search over 262K centroids took 4,466 s for 4M references on 16 threads, about 5 CPU core-hours per million points. That is 2.4 times the isolated measurement, because the CPU was shared with the C4 fit. Placement took 5 to 6 minutes per rule. Searches with more centroids per point count (C1's 1M cell) move to the GPU after C4.

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/c/c0-kmeans-262144{,-nearest,-majority}/` hold `c0.json`, the top-15 centroid ids, routed owners, and `reference.npy`/`query.npy`. Scores are in `l0/per-query/C_c0-kmeans-262144-*/4000000.npz`. Code: `experiments/ruler_20261109/c_layer.py`.
