# P0: what a Lance vector index exposes, and what a default one looks like

**Why.** Everything in the plan builds on reading a Lance index's centroids and its row-to-partition assignment. P0 pins the newest releases, checks the source reading against real indexes, converts both spaces to Lance tables, and builds the indexes the later steps use.

**Run.** 2026-11-19 9:27 PM to 2026-11-20 12:50 AM Eastern, beside the MONET 104M build (load 15 to 50 on 16 cores / 32 threads; every timing below was taken under that contention, at 8 or 12 threads as recorded). Code: `gsv:~/code/latent-basemap/experiments/lance_maps_20261119/lm.py` (tables, indexes, export, exact check). Outputs: `gsv:/data2/latent-basemap-research/lance-maps-20261119/` (`tables/`, `idx/<space>/<index>/`, `p0/`). Process log: `latent-labs/logs/process/2026-11-20_lance-index-maps.md`. Literature note: `research/markdowns/0312-lance-vector-index.md`.

## Answer to the stop condition

**Centroids and partition membership are readable from the released version.** `ds.centroids(index_name=...)` returns the centroids; `index_statistics` lists every segment's partition sizes; `auxiliary.idx` holds every row's id and PQ code partition after partition, and `lance.dataset.VectorIndexReader(ds, name).read_partition(p)` returns the same row lists (0 mismatches on 20 partitions per check). Every exported assignment was round-tripped `_rowid -> (fragment, offset) -> our row` on every row. So the plan continued.

## Versions

- pylance **14.0.3** and lancedb **0.41.0** (the newest releases on PyPI on 2026-11-20), numpy 2.5.5, pyarrow 26.0.1, plus faiss-cpu 1.16.0 and scipy 1.18.1 in the same environment (`gsv:/data2/latent-basemap-research/lance-maps-20261119/env`, freeze sha256 `6b57736611a0...`, checked before every step). No existing environment was changed.

## The source table against the release

| Question | Source reading (15.0.0-beta.25) | What the release did |
| --- | --- | --- |
| Default partition count | rows / target, capped at 4,096 | **As read.** Wikipedia (42.0M rows) 4,096; MONET (19.3M) 2,360 = 19.33M / 8,192 |
| Target partition size | 8,192 for IVF_PQ | As read (MONET's count above) |
| Training | 256 rows per partition, 50 iterations, tol 1e-4, hierarchical above 256 (16-way), global refinement after | Sample 256 x partitions (8,388,608 rows at 32,768) and 16-way hierarchy as read. **The global refinement is off by default** (`refine_iters = 0`); the plan's reading had it on |
| Growth | optimize splits over 4x target, joins under 1/4 | Thresholds present; measured in P4 |
| Reading the model | `centroids()`, `get_ivf_model()`, IndicesBuilder | As read; `get_ivf_model` exposes only `centroids`. Also `VectorIndexReader.read_partition` |
| Supplying a model | `ivf_centroids=...`, uncapped `num_partitions` | As read (32,768 accepted both ways) |
| LanceDB's docstring | "sqrt(rows)", but Lance's rule runs | Lance's rule runs (4,096 and 2,360) |
| Not in the plan's table: **row assignment** | | **Approximate.** When partitions x dim >= 1,000,000, every row is assigned by an HNSW search over the centroids at ef 15 (`SimpleIndex::may_train_index`; switch `LANCE_USE_HNSW_SPEEDUP_INDEXING`). Both spaces' default indexes are in this regime |
| Not in the table: sub-vectors | | pylance's `create_index` requires `num_sub_vectors`; LanceDB defaults it to dim/16 (24 and 48) |
| Not in the table: format details | aux rows by `_rowaddr` from index version 3; codebook `[256, M, dim/M]` | The release writes `_rowid` (equal to the address without stable row ids); the codebook tensor is labelled `[256, dim]` but laid out `[M, 256, dim/M]`; codes are transposed within each partition. Decoding by this layout reproduces Lance's `_distance` to 4 decimals |
| float16 vectors | | Indexed as they are; the tables stay float16 |
| Index statistics keys | | `index_type, name, num_indices, num_segments, segments[{uuid, uri, metric_type, num_partitions, sub_index{metric_type, nbits, num_sub_vectors, dimension, transposed}, partitions[{size}], centroids, loss, index_file_version}], num_indexed_fragments, num_indexed_rows, num_unindexed_*, num_indexed_rows_per_delta, updated_at_timestamp_ms`. Centroids will leave the statistics in a future release (`LANCE_INCLUDE_VECTOR_CENTROIDS`) |

## Tables

| Space | Rows | Dim | Bytes | Fragments | Write |
| --- | ---: | ---: | ---: | ---: | --- |
| Wikipedia MiniLM (L2's population, `row` = population position) | 41,963,755 | 384 f16 | 32.36 GB | 42 | 94 s |
| MONET pool (M1's kept rows, PCA-768) | 19,334,153 | 768 f16 | 29.75 GB | 20 | 82 s |

Physical order is the growth split (a seeded random half A, then the rest), so P4's half table is a set of whole fragments; it and every other index-specific copy is a hard-link clone (no vector bytes copied).

## The indexes (IVF_PQ, cosine)

| Space | Index | Partitions | Median rows | Largest | Empty | Over 32,768 | In nearest partition | PQ decode cos | Build | Core-h | Threads (load) | Index |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Wikipedia | **default s1** (LanceDB, defaults) | 4,096 | 10,117 | 24,476 | 0 | 0 | 96.0% | 0.789 | 284 s | 0.57 | 8 (35) | 1.21 GB |
| | default s2 | 4,096 | 10,140 | 29,502 | 0 | 0 | 96.1% | 0.789 | 270 s | 0.56 | 8 (38) | 1.21 GB |
| | default s3 | 4,096 | 10,085 | 25,250 | 0 | 0 | 96.5% | 0.790 | 203 s | 0.61 | 12 (13) | 1.21 GB |
| | default, exact assignment | 4,096 | 10,044 | 29,956 | 0 | 0 | 100.0% | 0.791 | 2,090 s | 6.94 | 12 (15) | 1.21 GB |
| | 32,768, Lance's k-means | 32,768 | 1,256 | 39,843 | 27 | 1 | 86.5% | 0.809 | 349 s | 1.00 | 12 (24) | 1.23 GB |
| | 32,768, our e-means 2^15 | 32,768 | 1,233 | 20,452 | 11 | 0 | 85.6% | 0.796 | 274 s | 0.85 | 12 (21) | 1.23 GB |
| MONET | **default s1** | 2,360 | 7,466 | 260,258 | 162 | 22 | 76.1% | 0.809 | 286 s | 0.58 | 8 (45) | 1.02 GB |
| | default s2 | 2,360 | 7,506 | 405,281 | 183 | 27 | 75.9% | 0.813 | 188 s | 0.58 | 12 (16) | 1.02 GB |
| | default s3 | 2,360 | 7,450 | 708,119 | 97 | 15 | 79.7% | 0.815 | 180 s | 0.56 | 12 (15) | 1.02 GB |
| | default, exact assignment | 2,360 | 7,882 | 43,256 | 0 | 1 | 100.0% | 0.845 | 1,117 s | 3.70 | 12 (24) | 1.02 GB |
| | 32,768, Lance's k-means | 32,768 | 546 | 342,429 | 1,790 | 8 | 80.2% | 0.883 | 702 s | 1.39 | 8 (30) | 1.07 GB |
| | 32,768, our e-means 2^15 | 32,768 | 502 | 22,205 | 7 | 0 | 84.1% | 0.893 | 197 s | 0.63 | 12 (10) | 1.07 GB |

"In nearest partition" = share of 20,000 sampled rows whose Lance partition has the nearest centroid (float32, squared L2 between the unit vector and the centroid, Lance's rule for cosine; the full-table GPU pass agrees: 96.1% on Wikipedia). "Seeds" are three builds; Lance's sample and k-means init are unseeded.

- **The default index's partitions are not Voronoi cells, and on MONET they are badly lopsided.** One in four MONET rows sits outside its nearest partition; one partition holds 260K to 708K rows (1.3% to 3.7% of the table) across the three builds, while 97 to 183 are empty. With exact assignment (one switch, everything else default) the same index has no empty partition and a largest of 43K, so the approximate assignment, not the k-means, makes the giants. Its price: 7.4x the wall time on Wikipedia and 3.9x on MONET, 6 to 12 times the CPU.
- **Our centroids make better partitions than Lance's own at 32,768.** Mean cosine of a row to its nearest centroid (200K sampled rows): Wikipedia 0.651 (e-means) against 0.633 (Lance), MONET 0.815 against 0.803. Under the same approximate assignment, MONET's largest partition is 22K with e-means centroids against 342K with Lance's, and 7 empty against 1,790.
- **Lance's k-means above the cap is not slow on this machine:** 74 s of IVF training on Wikipedia (8.4M-row sample, 12 threads) and 303 s on MONET (8 threads, load 30); the whole 32,768-partition build took 349 s and 702 s. Our e-means 2^15 fits on record took 509 GPU-s (Wikipedia, feeder-bound at one core) and 75 GPU-s (MONET) over every row, 3 epochs. The cap's comment ("slow KMeans") does not describe 32,768 on 42M rows.
- **PQ codes are coarse**: the decoded vector's cosine to the true vector has median 0.79 (Wikipedia, 24 bytes) and 0.81 to 0.89 (MONET, 48 bytes).

## Lance's exact search against ours

1,000 development queries, `use_index=False`, batch query path, k = 100 (MONET drops the query's own row):

| Space | True top 10 found | True top 100 found | Same row at the same rank | `_distance` vs 2(1 − cos) | Seconds per query |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | 99.87% | 99.80% | 83.1% | max error 7e-4 | 7.4 (one core; 118 GiB read) |
| MONET | 99.87% | 99.89% | 90.5% | max error 2e-4 | 7.4 (one core) |

The misses are rank ties at float16 precision (our truth is float32 over the same float16 bytes). Lance's flat batch search runs on one core and rescans the table per batch.

## Cost

- CPU: about 26 core-hours (index builds 18.6, exact checks about 4, tables and exports 0.5, the rest small).
- GPU: none in P0 itself.
- Disk: tables 57.8 GiB, 12 indexes 13.6 GB, exports 12 GB.

## What this means for the later steps

- P1 and P2 run on the default index s1 as a customer would have it, and also on the exact-assignment index, because the default MONET partitions are not a centroid layer a map can trust.
- The reverse direction of P3 (our centroids as the index's partitions) is the `32,768, our e-means 2^15` row above; P5 measures its search.

## Quiet repeats (2026-11-20 2:28 to 2:50 PM Eastern, nothing else of this run active, load 2 to 10, 12 threads)

| Space | Default build | 32,768 Lance build (IVF training) | e-means 2^15 fit (GPU, every row, 3 epochs) | Default build, largest partition / empty |
| --- | ---: | ---: | ---: | --- |
| Wikipedia | 159 s (0.51 core-h) | 272 s (69 s) | 173 s | 58,233 / 0 |
| MONET | 155 s (0.50 core-h) | 375 s (152 s) | 128 s | 433,019 / 70 |

The contended P0 timings above were 1.3 to 1.8 times these. A fourth MONET build shows the same lopsided partitions (largest 433K rows, 70 empty, 76.9% of rows in their nearest partition).
