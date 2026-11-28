# P4: growth

**Why.** A customer's table grows. P4 asks what Lance's own maintenance (`optimize_indices`, then a retrain) does to the partitions under a map built on them, and whether the map can take the new rows without moving the old ones.

**Run.** 2026-11-20 3:46 AM to 7:16 AM Eastern, beside other lanes (8 threads, load 5 to 25). Code: `lm.py` (`clone ... A`, `growappend`, `grow_opt`, `grow_retrain`, `grow_given`), `inpart.py` (`run ... grow`, `grow_place`), `lmg.py scoresub`, `search.py lance ... pqshort`. Outputs: `gsv:/data2/latent-basemap-research/lance-maps-20261119/idx/<space>/g_{half,opt,retrain,given}/`, `p2/<space>/g_half.umap-s0.s0{,.grown}/`, `maps/<space>/g_half.umap-s0.s0.grown.{N1x,N2}/`, `p5/<space>/lance-<space>-grow-g_half-*.json`.

**Arm.** P2's arm N2 (and N1x for comparison) on the default index, UMAP top. P2 named no arm that passes (see `p2-learning.md`); N2 is its best.

## Steps

1. **Half.** A hard-link clone holding the random half A (whole fragments, no bytes copied). Default LanceDB index on it, then P2 on it (half index's partitions, their own fine and mid levels, UMAP top of the half index's centroids).
2. **Append** the other half (one `Append` commit of hard-linked fragments) and run `optimize_indices()` with defaults (no retrain).
3. **Place the new rows** from the half map's centroids and positions (N1x's and N2's rules: each new row's 8 nearest partitions of the half index, its 15 nearest fine centroids among them), reading only the new rows. Old rows are copied unchanged.
4. **Score** the grown map on all rows, and on old rows and new rows separately (map neighbors and truth restricted to the subset; truth = the full true top 0.1% filtered to the subset, so it is about half the subset's own top 0.1% and for about half the queries slightly shorter; the same rule is applied to the full-table map for comparison).
5. **Count** what `optimize` split and joined.
6. **Retrain** (`optimize_indices(retrain=True)`), then rebuild once more with the pre-retrain centroids passed back in.

## What optimize did

| | Wikipedia | MONET |
| --- | ---: | ---: |
| Half index: partitions (rows / 8,192) | 2,561 | 1,180 |
| ... row assignment | exact (2,561 x 384 < 10^6) | exact (1,180 x 768 < 10^6) |
| `optimize_indices()` after the append | 832 s, 1.8 core-h | 926 s, 2.0 core-h |
| Partitions after | 2,615 | 1,254 |
| **Split** (one partition replaced by several) | 13 old partitions into 67 | 16 into 90 |
| Joined | 0 | 0 |
| Old rows in split partitions | 243,014 (1.2%) | 323,930 (3.4%) |
| Old rows whose partition's nearest old centroid changed | 319,794 (1.5%) | 87,017 (0.9%) |
| Fine centroids inside split partitions (would need a refit) | 3,798 of 327,869 (1.2%) | 5,061 of 151,051 (3.4%) |
| Segments after | 1 (merged) | 1 |
| Rows in their nearest partition after | 98.7% | 99.9% |

- **optimize is not frozen.** The split partitions were 16K to 22K rows in the half (Wikipedia) and doubled past the 4 x 8,192 line when the table doubled. Joins did not happen (no partition fell under 2,048).
- **What it touches in a map:** about 1 to 3% of the rows and fine centroids. In this run the new rows were placed against the half index's centroids (step 3), so the splits changed no position; a map that reads Lance's partition lists to place rows would need to refit the levels inside the 13 / 16 split partitions.

## The grown map

**No old row moved** (0 of 20,981,877 and of 9,667,076, checked position by position). New rows took 1,218 s / 2,113 s to place (2.6 / 4.8 core-h at 8 workers), one read of the new rows.

Wider score, all rows (4,096 development queries):

| Space | Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | Ref (L2 recipe) | 95.9 | 85.6 | 66.6 | 43.4 | 22.7 | 13.3 | 18.9 | 13.4 |
| | N2, built on all rows at once | 92.0 | 80.9 | 63.0 | 46.2 | 33.4 | 16.6 | 25.6 | 8.5 |
| | **N2 grown** (half, then appended) | 88.9 | 84.9 | 64.1 | 48.2 | 31.3 | 17.1 | 25.5 | 5.8 |
| | N1x grown | 89.0 | 84.5 | 55.9 | 38.0 | 30.8 | 17.3 | 25.6 | 5.8 |
| MONET | Ref (M1 chain) | 98.7 | 94.8 | 88.1 | 68.8 | 50.5 | 39.7 | 36.7 | 13.1 |
| | N2, built on all rows at once | 98.4 | 92.0 | 84.8 | 70.8 | 51.5 | 37.0 | 37.4 | 11.9 |
| | **N2 grown** | 97.9 | 95.2 | 84.4 | 73.1 | 50.0 | 39.4 | 37.0 | 9.1 |
| | N1x grown | 97.9 | 94.4 | 74.2 | 59.9 | 49.8 | 39.7 | 37.3 | 9.8 |

Old rows against new rows (subset scores, N2):

| Space | Map | Subset | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | B15 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | grown | old | 88.7 | 76.3 | 56.7 | 39.5 | 26.0 | 17.2 | 8.3 |
| | grown | new | 87.8 | 75.4 | 56.1 | 39.0 | 25.5 | 17.0 | 8.0 |
| | all at once | old | 91.1 | 69.7 | 57.3 | 39.3 | 24.3 | 16.6 | 11.7 |
| | all at once | new | 91.0 | 69.8 | 57.3 | 39.3 | 24.4 | 16.6 | 11.6 |
| MONET | grown | old | 97.7 | 90.1 | 80.5 | 62.4 | 38.7 | 39.6 | 12.7 |
| | grown | new | 97.5 | 89.8 | 80.1 | 62.2 | 38.5 | 39.4 | 12.6 |
| | all at once | old | 97.6 | 87.7 | 81.1 | 63.1 | 36.2 | 37.1 | 16.2 |
| | all at once | new | 97.7 | 87.8 | 81.1 | 63.1 | 36.2 | 37.1 | 16.5 |

- **New rows are mapped almost as well as old ones**: within 1 point at every depth on both spaces.
- **The grown map trades the near end for the middle.** Against the map built on all rows at once, it loses 3.1 (Wikipedia) and 0.5 (MONET) at 15 and 2.7 / 2.8 on B15, and gains 4.0 / 3.2 at 100 and 2.0 / 2.3 at 2,000. The cause is the finest level's density: fitted at one centroid per 64 rows of the half, it is one per 128 rows after the table doubles, so the 15 nearest rows are less sharply placed while each centroid's neighborhood is larger. A table that grows by more than a fraction of itself needs its fine level refitted, which a partition-by-partition pass can do one partition at a time.

## Retraining

| | Wikipedia | MONET |
| --- | ---: | ---: |
| `optimize_indices(retrain=True)` | 265 s, 0.55 core-h | 365 s, 0.69 core-h |
| Partitions after (rows / 8,192, capped) | 4,096 | 2,360 |
| Rows whose partition changed (each new centroid matched to its nearest old one) | **56%** | **46%** |
| Retrained centroid to its nearest old one, cosine: median / 5th percentile / min | 0.918 / 0.797 / 0.365 | 0.887 / 0.547 / 0.283 |
| Old centroids no new centroid is nearest to | 378 of 2,615 | 111 of 1,254 |
| Rebuilt with the old centroids passed in (`ivf_centroids`): rows that change partition | **2.9%** | **0.11%** |
| ... build time | 291 s | 937 s |
| Rows in their nearest partition after retrain | 96.6% | **83.6%** (50 empty, largest 376K) |

- **A routine retrain replaces the partitions a map is built on**: half the rows change partition and the partition count changes. A map keyed to partitions would have to be rebuilt.
- **Passing the old centroids back in prevents it.** The remaining 2.9% on Wikipedia are rows the approximate assignment (P0) puts elsewhere; on MONET (exact assignment at this size) 0.11%.
- **On MONET the retrain made the index worse**: going from 1,254 to 2,360 partitions crossed the 10^6 (partitions x dim) line where Lance switches to the approximate HNSW assignment, and the lopsided partitions of P0 came back.

## Search recall before the append, after it, and after the retrain

IVF_PQ, 500 development queries, recall against our exact truth (before the append: the exact top 100 within half A), one query at a time, 8 threads:

| Space | Stage | Partitions | nprobes 16: R@10 / R@100 | nprobes 16, refine 20 | nprobes 64, refine 20 | ms (nprobes 16, refine 20) |
| --- | --- | ---: | --- | --- | --- | ---: |
| Wikipedia | half, before append | 2,561 | 0.438 / 0.398 | 0.875 / 0.794 | 0.960 / 0.860 | 14.7 |
| | after append + optimize | 2,615 | 0.460 / 0.403 | 0.880 / 0.794 | 0.957 / 0.856 | 11.9 |
| | after retrain | 4,096 | 0.447 / 0.395 | 0.852 / 0.769 | 0.938 / 0.841 | 12.0 |
| MONET | half, before append | 1,180 | 0.495 / 0.597 | 0.975 / 0.957 | 0.991 / 0.976 | 46.4 |
| | after append + optimize | 1,254 | 0.483 / 0.572 | 0.974 / 0.954 | 0.990 / 0.971 | 50.9 |
| | after retrain | 2,360 | 0.455 / 0.537 | 0.930 / 0.909 | 0.942 / 0.922 | 52.0 |

- Append plus optimize kept recall (with refinement) within 0.5 points on both spaces. The retrain lowered it by 2 to 4.5 points with refinement, most on MONET, for the reason above.

## Cost

- Wikipedia: half index 969 s (2.2 core-h), half P2 1,453 s (3.3 core-h), optimize 832 s (1.8), placement 1,218 s (2.6), retrain 265 s (0.6), given 291 s, searches about 6 min. About 11 core-hours.
- MONET: half index 390 s (0.9), half P2 1,961 s (4.6), optimize 926 s (2.0), placement 2,113 s (4.8), retrain 365 s (0.7), given 937 s, searches about 8 min. About 14 core-hours.
- GPU: half-index UMAP and 15-nearest-partition passes (minutes), scores (about 25 GPU-minutes).
- Disk: indexes and exports about 8 GB per space at peak; the Wikipedia growth clone was deleted after P4 (exports kept).
