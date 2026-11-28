# P3: Leiden inside the index, and where the map lives in Lance

**Why.** If a map is to sit on top of a Lance table, its containers should come from what the index already has, and its results should live in Lance beside the index, readable with ordinary Lance queries.

**Run.** 2026-11-20 2:11 AM to 6:06 AM Eastern. Code: `gsv:~/code/latent-basemap/experiments/lance_maps_20261119/contain.py` (stream, Leiden, nested Leiden, comparison; Q10's `leiden` and F4's balance rule reused unchanged), `store.py` (columns, centroid table, queries). Outputs: `gsv:/data2/latent-basemap-research/lance-maps-20261119/p3/<space>/`. Index: the default index s1 of each space (the customer's), fine centroids from P2's run on it.

## Containers

Nodes are the index's partitions (Wikipedia 4,096, MONET 2,360), weighted by their row counts (Lance's own assignment), with each partition's 15 nearest partitions as the graph. Leiden (CPM) with F4's balance rule at a target of 150, seeds 0 and 1. Sub-containers: nested Leiden inside each container over P2's fine centroids (one per 64 rows; Wikipedia 655,689, MONET 302,161; graph = each fine centroid's 15 nearest among the fine centroids of its partition's 8 nearest partitions; mass = rows whose nearest fine centroid it is), to about 2,048 overall.

"True 15 in container" is the share of a query's true 15 nearest rows that are in the query's own container (M1's measure). Seed agreement is the adjusted Rand index between the two seeds' row labels (2M sampled rows).

| Space | Set | Groups | Median rows | Largest | Smallest | Gini | True 15 in container | Seed agreement (ARI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | **Leiden over the index's partitions**, s0 | 147 | 276,446 | 629,158 | 84,471 | 0.21 | 63.6 | **0.89** |
| | same, s1 | 145 | 272,833 | 629,158 | 100,020 | 0.22 | 63.6 | |
| | e-means 150 over the partitions (Q10's comparison) | 150 | 260,055 | 831,421 | | 0.26 | 62.8 | |
| | Leiden over our e-means 2^15 (one per 1,280 rows; no Q10 set exists for this space) | 145 | 260,477 | 646,033 | 81,045 | 0.26 | **67.2** | 0.71 |
| | **Sub-containers** over P2's fine centroids | 2,095 | 18,711 | 58,959 | 3,007 | 0.27 | 51.4 | |
| MONET | **Leiden over the index's partitions**, s0 | 146 | 123,499 | 323,940 | 3,578 | 0.32 | 79.9 | **0.86** |
| | same, s1 | 153 | 119,813 | 311,520 | 20,362 | 0.31 | 79.4 | |
| | e-means 150 over the partitions | 150 | 115,504 | 499,150 | | 0.32 | 78.7 | |
| | M1's Leiden ~150 (Q10 rule, one centroid per 500 rows, exact assignment) | 145 | 126,425 | 312,391 | 36,056 | 0.30 | **89.6** | |
| | **Sub-containers** over P2's fine centroids | 2,189 | 8,320 | 36,539 | 193 | 0.30 | 73.6 | |
| | M1's nested ~2,048 | 2,049 | 8,932 | 35,161 | 232 | 0.30 | **79.4** | |

- **Containers from the index alone hold fewer of a query's neighbors than ours**: 3.6 points fewer than Leiden over our 2^15 on Wikipedia, 9.7 fewer than M1's on MONET (5.8 for sub-containers). The MONET gap is mostly the index's approximate row assignment: a quarter of its rows sit outside their nearest partition (P0), and a partition is the unit a container is built from.
- **They are more stable across Leiden seeds** (ARI 0.89 and 0.86, against 0.71 for Leiden over 32,768 nodes): 4,096 or 2,360 weighted nodes leave Leiden fewer choices.
- **Cost is small.** Leiden at 150 over the partitions: 24 s (Wikipedia), 10 s (MONET), single thread. Nested sub-containers: 36 min (Wikipedia, 655K fine nodes) and 16 min (MONET), single thread.
- Size spread (gini 0.21 to 0.32) matches the existing sets'.

## Stored in Lance, beside the index

**Row columns** on the customer's table, added with `ds.merge(table, left_on='row')`: `x, y, z` (float32, P2's N1x positions), `leaf` (nearest fine centroid), `sub`, `container` (int32). The vectors are not rewritten: merge writes new data files beside the old ones, and the vector index stays valid.

| Space | Merge | Bytes added | Scalar indexes (BITMAP on container, BTREE on sub, leaf, x, y, z) |
| --- | ---: | ---: | --- |
| Wikipedia (42.0M rows) | 119 s | 2.20 GB | 7 to 14 s each |
| MONET (19.3M rows) | 65 s | 1.03 GB | 4 to 12 s each |

The bytes added are about twice the payload (24 B per row): the merge also writes the join key and per-file overhead.

**Centroid table** `tables/<space>-centroids.lance`: one row per centroid with `id, level (0 = partition, 1 = fine), parent, partition, container, sub, fine_id, vector (float32), x, y, z`, a BITMAP index on `level` and its own IVF_PQ index (LanceDB default: 80 and 37 partitions).

| Space | Rows | Bytes | Index build |
| --- | ---: | ---: | ---: |
| Wikipedia | 659,785 | 1.00 GB | 8.8 s |
| MONET | 304,521 | 0.96 GB | 45 s |

## The queries a product would run

Median and 95th-percentile latency (CPU, 12 Lance threads, warm page cache, other jobs running) and bytes read as reported by Lance's scan statistics:

| Query | Wikipedia ms (p95) | Bytes read | MONET ms (p95) | Bytes read |
| --- | ---: | ---: | ---: | ---: |
| Every row of a container (`filter='container = k'`; `row, x, y, z`; 133K / 48K rows returned) | 276 (318) | 587 MB | 186 (361) | 273 MB |
| Vector search restricted to the query's container (`nearest`, k = 15, prefilter) | 52 (82) | 11.2 MB | 49 (165) | 3.3 MB |
| Rows in a box around a map position (`x, y, z BETWEEN`; 2% of the extent per side; 89K / 97K rows returned) | 347 (591) | 408 MB | 288 (398) | 243 MB |
| Position of a new vector (one centroid-table search, k = 15 fine centroids, nprobes 8, refine 4, then micro_source10) | 3.4 (4.2) | | 40 (55) | |

- **Placing a new vector costs one small Lance query.** Against the arm's own exact placement, the median position error is 0.05 (Wikipedia) and 0.01 (MONET) of a fine centroid's nearest-neighbor gap; 91% and 94% of the 200 test rows land within one gap.
- **Container and box reads cost far more bytes than the rows they return** (about 4.4 KB per returned row on Wikipedia for 16 bytes of payload): the filter is answered by the scalar index, but the matching rows are scattered over every fragment, so Lance reads whole pages. Rows that are read together on a map should be written together, which a customer's table is not.

## The reverse direction

A Lance index with our 2^15 e-means centroids passed in as its partitions (`ivf_centroids`) was built in P0 (`ivfpq_e32k`, 274 s on Wikipedia, 197 s on MONET). Its partitions are better balanced than Lance's own at the same count (MONET largest 22K against 342K; 7 empty against 1,790). P5 measures its search.

## For G12

- The stored form works with stock Lance and costs about 2.2 GB of columns and 1 GB of centroid table per 42M rows.
- Containers from the index's partitions are cheap and stable but hold 4 to 10 points fewer of a query's neighbors than containers from our centroids. On MONET, that gap would close only with exact row assignment.
