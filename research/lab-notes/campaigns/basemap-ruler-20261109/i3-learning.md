# I3: wider neighborhoods, separation, and leaves that follow density

**Why.** The owner's look at the 84.7M maps (November 16) showed the 15-neighbor score hiding a steep falloff: 2^21's share of a query's true top 0.1% drops from about 97% at 15 neighbors to about 40% at 2,000. Refinement for evenness was dropped. Positions stay as the network gives them, and density is treated as information, so a dense leaf is split rather than its points moved. I3 measures the falloff on everything already built, measures separation at 15 and 400 neighbors, and compares three leaf rules. No pass line.

**Setup.**
- **Maps, from saved positions:**
  - MiniLM 84.7M: the network alone (N2 and N6), and 2^18 and 2^21 under each network.
  - MONET 69.7M: the network alone (N6), and 2^18, 2^20 and 2^21p.
  - OpenAlex and MiniLM at 4M: the network alone and T3's 262K layer.
  - Layer maps use d50 queries. MiniLM full size uses outside queries only (2,890 of 4,096; the rest are rows of D2), in the wider score and in separation.
- **Wider score:** for k = 15, 100, 400 and 2,000, the share of a query's k nearest map rows whose cosine to the query is at or above its top-0.1% (and top-1%) threshold.
  - At full size the thresholds come from the truth contexts.
  - At 4M they come from an exact GPU pass (seconds).
  - Paired over queries.
- **Separation (full size):** the share of a query's 15 and 400 nearest map rows in its own Q10 Leiden container (seed 0, about 150 and about 2,048), beside the share of its true 15 (Q10's stream) and true 400 (a GPU pass over each population). No containers exist at 4M, so separation is full size only.
- **Leaves** on the network-position layers (MiniLM 2^21 under N6, MONET 2^20), with the same target of about 74 rows per leaf:
  - **grid:** the uniform grid, Q7's rule (the smallest grid with a mean occupied leaf of at most 74), the current rule;
  - **octree:** a cube octree splitting any cell over 150 rows, to depth 21;
  - **centroid:** Q9's centroid leaves at full size. A row's leaf is its nearest layer centroid; leaves over 150 are split by spherical k-means on member vectors; leaves under 20 are merged into the first of their centroid's 16 nearest centroids that is not small. Q9 merged by nearest leaf mean over all leaves, which at 1M leaves is too large a search.
- **Leaf measures:**
  - leaf sizes and depth;
  - the share of a query's true 15 in its own leaf, and in its leaf or a touching leaf. "Touching" is box contact for the grid and octree, and Q9's 26 nearest leaves by mean member position for centroid leaves;
  - how many leaves one of I4's 20 level-2 containers touches.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/i3w.py`. Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/i/i3w/` (`report.json`, `<space>/wide-*.npz`, `sep-*.json`, `leaves-*.json`).

## The wider score

Share of a query's k nearest map rows in its true top 0.1% (top 1% in brackets at k = 2,000), in points.

| Space | Map | References per centroid | k = 15 | 100 | 400 | 2,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MiniLM 84.7M | network N2 | | 39.3 | 39.7 | 39.3 | 38.1 (67.7) |
| | network N6 | | 41.3 | 41.0 | 40.5 | 39.2 (70.0) |
| | 2^18, N2 | 323 | 93.7 | 92.6 | 80.8 | 45.6 (70.8) |
| | 2^18, N6 | 323 | 93.6 | 92.6 | 80.9 | 45.6 (71.5) |
| | 2^21, N2 | 40 | 97.2 | 68.2 | 45.3 | 37.4 (66.0) |
| | 2^21, N6 | 40 | 97.1 | 68.2 | 45.7 | 37.8 (66.9) |
| MONET 69.7M | network | | 77.3 | 77.4 | 77.1 | 76.0 (94.2) |
| | 2^18 | 266 | 98.9 | 98.3 | 88.2 | 75.9 (94.8) |
| | 2^20 | 66 | 99.3 | 90.9 | 79.5 | 74.6 (94.5) |
| | 2^21p | 33 | 98.7 | 84.9 | 78.5 | 75.0 (95.2) |
| OpenAlex 4M | network | | 46.7 | 45.1 | 41.1 | 29.7 (66.0) |
| | 262K | 15 | 85.2 | 58.6 | 42.5 | 27.0 (62.1) |
| MiniLM 4M | network | | 35.7 | 34.8 | 32.4 | 24.8 (59.2) |
| | 262K | 15 | 77.7 | 49.5 | 33.9 | 22.1 (54.9) |
| OpenAlex 18.27M (Q19) | network | | 47.8 | 47.2 | 46.0 | 41.4 (74.1) |
| | 2^20 d50 | 17 | 92.8 | 67.7 | 51.5 | 40.6 (73.2) |

Paired differences (95% intervals):

| Pair | k = 15 | 100 | 400 | 2,000 |
| --- | --- | --- | --- | --- |
| MiniLM 2^21 − 2^18 (N6) | +3.5 (+3.1, +3.9) | −24.4 (−25.2, −23.5) | −35.2 (−36.0, −34.3) | −7.8 (−8.4, −7.2) |
| MiniLM 2^21 N6 − 2^21 N2 | −0.1 | 0.0 | +0.4 (−0.2, +1.0) | +0.4 |
| MiniLM network N6 − N2 | +2.0 (+1.2, +2.7) | +1.3 | +1.2 | +1.2 |
| MONET 2^20 − 2^18 | +0.4 | −7.4 (−7.9, −6.9) | −8.7 (−9.3, −8.0) | −1.3 |
| MONET 2^21p − 2^20 | −0.6 | −6.0 | −1.0 | +0.4 |
| MONET 2^20 − network | +22.0 | +13.5 | +2.4 | −1.3 (−1.9, −0.8) |
| OpenAlex 4M 262K − network | +38.5 | +13.6 | +1.4 | −2.7 (−3.0, −2.4) |

- **The centroid count sets the 100 to 2,000 range; the network does not.**
  - The layer holds a query's top 0.1% out to roughly the number of rows a few centroids own. 2^18 (323 rows per centroid) keeps 92.6 at 100 neighbors and 80.8 at 400; 2^21 (40 per centroid) falls to 68.2 and 45.3.
  - Fewer centroids lose 3.5 points at 15 and gain 24 to 35 points at 100 to 400. MONET shows the same ordering across 2^18, 2^20 and 2^21p.
  - Under the layer, N6 and N2 are identical at every k (within 0.4). N6 lifts the network alone by about 1 to 2 points at every k.
- **At 2,000 neighbors every layer is back at the network alone, or slightly under it** (−1.3 to −2.7 on MONET, OpenAlex and MiniLM 4M). Past a few hundred neighbors the map is the network's map, and the network is flat: MiniLM 39 to 41, MONET 76 to 77, OpenAlex 41 to 48 at every k.
- **So the range from 100 to 2,000 is a global-structure problem.** A coarser layer moves the step outward. Lifting the far end needs a better network, or a layer that is coarse at large scale and fine at small scale: a nested or two-level file (I2's nested8 under 2^18 parents is one).
- **The same holds on OpenAlex at 18.27M with labels (Q19).** 2^20 at 17 references per centroid falls 92.8, 67.7, 51.5, 40.6. Topic agreement among the 15 nearest rises from 17.4 to 30.3 under the layer; among 2,000 it is 15.2 against the network's 15.0.

## Separation

Share of a query's map neighbors in its own container, beside the share of its true neighbors (in points).

| Space | Map | ~150: map 15 / true 15 | ~150: map 400 / true 400 | ~2,048: map 15 / true 15 | ~2,048: map 400 / true 400 |
| --- | --- | --- | --- | --- | --- |
| MiniLM | network N2 | 56.9 / 73.2 | 57.3 / 67.1 | 34.0 / 62.6 | 34.2 / 53.6 |
| | network N6 | 58.9 | 59.1 | 35.8 | 35.8 |
| | 2^18 N6 | 73.4 | **69.1** | 62.2 | **56.1** |
| | 2^21 N6 | 71.6 | 59.2 | 59.7 | 39.4 |
| | (2^18 and 2^21 under N2 within 0.6 of N6) | | | | |
| MONET | network | 81.8 / 88.6 | 81.9 / 86.4 | 63.6 / 78.8 | 63.2 / 74.2 |
| | 2^18 | 85.7 | 82.2 | 74.1 | 67.6 |
| | 2^20 | 86.0 | 80.2 | 74.5 | 62.6 |
| | 2^21p | 85.8 | 80.2 | 74.5 | 62.0 |

- **At 15 neighbors every layer comes close to what the embedding allows.** It is within 0 to 5 points of the true share; the network alone is 7 to 29 points short.
- **At 400 neighbors only the coarse layer holds.**
  - MiniLM 2^18 keeps 56.1% of a query's 400 nearest map rows in its 2,048-container, more than the true 400 (53.6). The coarse cells group whole regions.
  - 2^21 keeps 39.4, close to the network alone (35.8). Past the cell size, the fine layer mixes containers as much as the network does.
  - On MONET, 2^20 and 2^21p sit at 62 at 400 neighbors, slightly under the network (63.2). 2^18 keeps 67.6.

## Leaves that follow density

| Space | Rule | Leaves | Median rows | Largest | Rows in leaves > 300 | Depth (max / median) | True 15 in own leaf | Own or touching | Leaves per level-2 container (median, max) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| MONET 2^20 | grid (1,522³) | 999K | 6 | 37,854 | 60.9% | | 38.5 | 61.8 | 1,325, 5,701 |
| | octree | 1.46M | 38 | 273 | 0.0% | 21 / 12 | 24.7 | 37.6 | 1,938, 5,837 |
| | centroid | 1.01M | 63 | 388 | 0.006% | | 36.2 | 52.7 | 1,650, 4,963 |
| MiniLM 2^21 | grid (540³) | 1.15M | 13 | 58,244 | 56.3% | | 23.5 | 41.6 | 3,295, 20,879 |
| | octree | 1.84M | 37 | 330 | 0.0004% | 21 / 11 | 18.5 | 27.3 | 4,335, 26,857 |
| | centroid | 1.69M | 46 | 419 | 0.001% | | 23.4 | 29.5 | 3,927, 24,961 |

- **Both adaptive rules remove dense leaves entirely.** No more than 0.006% of rows sit in leaves over 300, against 56 to 61% on the grid.
  - The octree's largest leaves (273, 330) are rows whose positions coincide below depth 21.
  - The centroid rule split 40,830 MONET centroids and 1,605 MiniLM centroids over 150 rows, and merged 78K and 398K small ones.
- **What they cost in same-leaf share differs:**
  - **Centroid leaves keep as many of a query's true 15 in its leaf as the grid** (MiniLM 23.4 against 23.5; MONET 36.2 against 38.5). The grid's share comes from its giant leaves, where most neighbors share a leaf because most rows do.
  - **The octree loses** 14 and 5 points against the grid: its cube boundaries cut through dense clusters.
  - With touching leaves the grid leads (61.8 and 41.6). On MiniLM, centroid leaves' 26-nearest-leaf adjacency adds only 6 points.
- **Density is not a problem once leaves adapt to it.** The dense regions become many leaves (a level-2 container spans 1,300 to 4,300 leaves at median), not a few giant ones.
- **Q9's centroid leaves are the better adaptive rule.** They match the grid's same-leaf share with no oversized leaves, and they need no positions to build.

## Resources

- **GPU:** about 0.2 hours (true-400 passes over 84.7M and 69.7M rows, the 4M thresholds).
- **CPU:** about 20 core-hours (16 wider-score maps, 4 at a time, each a 3D tree over the population with 2,000-neighbor queries and 8.2M vector gathers; separation; leaf rules).
- **Storage:** 2.7 GiB (2,000-neighbor id caches, true-400 ids, leaf labels).
