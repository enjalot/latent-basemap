# M1: the MONET world compute for Latent Hunt (C1 to C7)

**Why.** Plan `latent-labs/guides/plan-hunt-monet-world-20261117.md` builds three MONET worlds for the hunt cluster prototype. Its compute (C1 to C7) applies the ruler's findings to the whole 19.3M-image pool: a chained map in place of the 12M parametric head's map, containers from Leiden over centroids, and leaves from centroids. C7 scores both maps on the same queries. Run 2026-11-17, 7:10 to 9:08 pm Eastern.

**Code and outputs.** `gsv:~/code/latent-basemap/experiments/ruler_20261109/m1.py`, lanes `m_gpu.sh` and `m_cpu.sh`. Outputs are in `gsv:/data2/latent-basemap-research/ruler-20261109/m/hunt-monet/` (33 GiB, 28 of it the PCA-768 copy).

## C1: rows

- **The pool is rows [0, 19,344,847) of the ruler's MONET row space.** `vector-sources.json` lists pool-20m first. The id prefix and id value of every one of those rows equal the pool's `id.npy`, row by row: 0 mismatches. The same check shifted by one row matches 0 rows. Only row ids were read.
- **Dropped 10,694 rows; 19,334,153 kept.** These are the pool rows in any universality MONET role of kind heldout, sealed_metadata_only or fitted_rotation, in the evaluation query set, or among the benchmark's dev and test query rows. No pool row shared an identity component with a held row. Of the 67,072 held rows, 10,694 are in the pool. The per-role counts are in `roles.json`.
- **4,096 scoring queries.** They are drawn uniformly over the kept rows with `default_rng(20261118)` and stay in the world (`queries.npy`, `queries-pos.npy`).

## C2 to C6: vectors, centroids, map, containers, leaves

| Step | What ran | Time | Result |
| --- | --- | --- | --- |
| C2 | Frozen PCA-768 (`/data2/monet/random-dino-6m/pca768-model.npz`), float16, in `rows.npy` order | 218 s, CPU | All 19,334,153 rows match the registered BLAKE2b digests |
| C3 | Spherical e-means, 3 epochs, streamed in H2's block order: 2^15, 2^16, 2^18, plus 38,668 for Q10 and 150 for the e-means fallback | 2^18 150 s, 2^16 75 s, 2^15 75 s, Q10 81 s, GPU | One empty centroid at 2^16, none elsewhere |
| C4 search | Exact top 15 of each row among the 2^18 centroids; each 2^18 centroid against the 2^15; the queries' exact top 0.1% (19,334 rows, own row excluded) | 356 GPU-s in all (truth 30 s) | `top15-18.i32.npy`, `true-top.i32.npy` |
| C4 map | Top: umap-learn 0.5.12 on CPU over the 2^15 centroids (15 neighbors, `min_dist` 0.1, cosine, seed 0), started from each centroid's mean position on the head's map. Then 2^18 against its 15 nearest 2^15, and rows against their exact 15 nearest 2^18, by `micro_source10` at radius 0.45. Then `robust_percentile_cubify` (0.1 to 99.9, 2% pad). | top 9 s, placement 388 s on 12 threads | `map/coords3d.f32.npy`; 0.03% of rows clipped by the frame |
| C5 | Leiden over the 38,668 Q10 centroids with the balance rule, target 150, seed 0; I4's `level2` inside each; e-means 150 as the fallback | 30 min, CPU | See the next table |
| C6 | Leaf = nearest 2^16 or 2^18 centroid; any leaf over 4 times the mean split by spherical k-means; any under a quarter merged into its nearest neighbor; 8 pictures per leaf (the members nearest the mean) | 56 min each, CPU | `leaf-{16,18}.i32.npy`, `leaves-{16,18}.json` |

Deviation: the plan said a cuML UMAP for the top. It ran in umap-learn because cuML forces a brute-force kNN when given a seed. At 32,768 points the CPU run took 9 s.

**Groups.**

| Set | Groups | Median rows | Largest | Smallest | True 15 in the query's group | Rows in groups over 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leiden ~150 (`labels-l1`) | 145 | 126,425 | 312,391 | 36,056 | 89.7% | 100% |
| Leiden nested ~2,048 (`labels-l2`) | 2,049 | 8,932 | 35,161 | 232 | 79.4% | 100% |
| e-means 150 (`labels-emeans150`) | 150 | 119,922 | 390,317 | 37,437 | 83.7% | 100% |
| Leaves 2^16 (`leaf-16`) | 75,661 | 210 | 1,609 | 1 | 49.9% | 51.6% |
| Leaves 2^18 (`leaf-18`) | 292,343 | 55 | 499 | 1 | 38.0% | 0.4% |

- The Leiden ~150 partition raised 165 raw groups. The balance rule merged 26 and split 4 (gini 0.28).
- The leaf passes merged 489,302 small 2^16 leaves and split 1,719 giants. At 2^18 they merged 873,582 and split 2,159.
- Half the rows still sit in 2^16 leaves over 300 images. The mean leaf is 295 images, so this is the size, not giants.

## C7: the two maps on the same 4,096 queries

Wider score: the share of the k nearest map rows that are in the query's true top 0.1%. B15: the true 15 found among the 15 nearest on the map. R0.1%: the share of the true top 0.1% inside the map's nearest 0.1%.

| Map | k = 15 | 100 | 400 | 2,000 | 10,000 | B15 | R0.1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| head (12M network, hunt-lab `monet-19m`) | 79.4 | 79.0 | 78.2 | **74.5** | **59.4** | 2.8 | **46.5** |
| chained (C4) | **98.7** | **94.8** | **88.1** | 68.8 | 50.5 | **13.1** | 39.7 |

- **The chained map wins near the query and loses far from it.**
  - Up to 400 neighbors it is 10 to 19 points better than the head's map, and it finds 4.7 times as many of the exact 15.
  - From 2,000 neighbors on, the head's map is 6 to 9 points better, and it holds more of the top 0.1% (46.5 against 39.7).
  - This repeats the ruler's MiniLM result: a chain fixes the fine scale, and the network's broad layout is better than a UMAP of 32,768 centroids.

**Hull measures** (the lab's, densest 30% core, 96 directions, 2M-row sample):

| Map / containers | Core purity, median | Core coverage | Core rows in 0 / 1 / 2 / 3+ hulls |
| --- | ---: | ---: | --- |
| head / Leiden ~150 | 89.2 | 28.9 | 63.2 / 34.2 / 2.6 / 0.0 |
| head / e-means 150 | 85.0 | 29.0 | 45.7 / 38.6 / 13.4 / 2.3 |
| chained / Leiden ~150 | **93.3** | 28.6 | 60.0 / 34.6 / 5.1 / 0.3 |
| chained / e-means 150 | 89.3 | 28.8 | 46.7 / 37.9 / 11.7 / 3.6 |

- **Core hulls are purer on the chained map.** The gain is 4 points for both container sets.
- **Leiden is purer than e-means on both maps.**
- Full hulls (every member) overlap almost completely on every map: about 98% of rows are inside three or more hulls. Only the core measure separates the maps.

## C8 (added by the owner's session on 2026-11-18): travel to the container

`scores/travel.json` was computed from these outputs by `m_travel.py`. The table is in the plan's C8 section. In short:
- About a third of the images sit more than one container spacing from their container's center on either map.
- Leiden puts 8 to 9 points more images at home than e-means.
- The chained map does not reduce travel.

Lab step 6 copies `travel_median`, `spread` and `home` into each container and sub-container record of the bundles.

## Cost

- **GPU:** about 13 GPU-minutes: fits 6.5 min, search 6 min, two map passes about 1 min.
- **CPU:** about 6 core-hours: C2 0.3, placement 1.3, Leiden 0.5, leaves 1.9, hulls and scores 1.5, rest small.
- **Storage:** 33 GiB new. `pca768.f16.npy` (28 GiB) can be deleted once the bundles are accepted.

All within plan A's ceilings (2 GPU-stage hours, 60 CPU-core hours, 40 GiB).
