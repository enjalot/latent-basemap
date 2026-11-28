# G12: maps built on top of a Lance vector index

**Plan:** `latent-labs/guides/plan-lance-index-maps-20261119.md`, steps P0 to P6. **Run:** 2026-11-19 9:27 PM to 2026-11-20 3:14 PM Eastern on gsv, shared with the MONET 104M build until about 9:20 AM. **Releases:** pylance 14.0.3, lancedb 0.41.0 (the newest). **Code:** `gsv:~/code/latent-basemap/experiments/lance_maps_20261119/`. **Outputs:** `gsv:/data2/latent-basemap-research/lance-maps-20261119/`. **Step pages:** `p0-learning.md` to `p5-learning.md` beside this one. **Literature note:** `research/markdowns/0312-lance-vector-index.md`. **Process log:** `logs/process/2026-11-20_lance-index-maps.md`.

Spaces: Wikipedia MiniLM (41,963,755 x 384), the MONET pool (19,334,153 x 768) and LAION CLIP (30,369,256 x 768). Every map is scored on 4,096 development queries at 15 / 100 / 400 / 2,000 / 10,000 neighbors (share of the k nearest map rows in the true top 0.1%), the shares at 0.1% and 1%, and B15, paired against the reference build already on record (Wikipedia: L2's recipe; MONET: M1's chain). The scorer reproduces both references exactly. No sealed set was opened.

## Answers in brief

1. **What an index and our chain share.** One level of centroids and every row's membership, readable from the index files. The index lacks positions, finer levels and exact membership; our chain lacks the index's codes and search path. Table below.
2. **A map from the index alone** (rows placed among their 15 nearest partition centroids) gives the far range and no near range: on the default index 51 / 75 at 15 neighbors against the reference's 96 / 99, but equal or better from 2,000 neighbors on. On a 32,768-partition index built on our centroids it reaches 79 / 96 at 15 and is ahead of the reference from 400 on.
3. **e-means inside the partitions works, and passes on one space.** On the 32,768-partition index with our centroids, one fine level inside each partition (N1x) is within 2 points of the reference at 15, 100, 400 and 2,000 on MONET (−0.3, +1.3, +3.0, +0.1). On Wikipedia it fails only at 15 (−4.0; +5.8 at 400, +10.0 at 2,000); LAION shows the same shape. On the default index (10,000 rows per partition) no arm passes; adding depth inside the partitions does not fix it.
4. **Our centroids can be the index's partitions.** Rescaled to their members' mean, they search as well as or better than Lance's own 32,768 k-means on Wikipedia and LAION (+4 to +8 points of R@10 at nprobes 16 to 64), and 4 points worse on MONET at high probe counts. They also give far more even partitions (MONET: largest 22K rows against 342K).
5. **Growth.** New rows are mapped as well as old ones, no old row moves, `optimize_indices` splits 1 to 3% of the partitions, and a retrain moves half the rows to different partitions unless the old centroids are passed back in (then 0.1 to 3%).
6. **Cost.** The passing recipe takes 7 passes over the vectors (our build: 9 to 11) and about 0.3 to 0.6 CPU core-hours plus 4 to 7 GPU-seconds per million rows; it adds about 0.1 KB per row beside the index.

**One release issue matters more than any of these:** at the scale of these tables Lance assigns rows to partitions by an approximate HNSW search over the centroids (ef 15), so a quarter of MONET's rows sit outside their nearest partition, and one partition holds up to 708K rows while up to 183 are empty. It costs MONET maps up to 14 points (I0) and search 5 points of recall at nprobes 16; the exact assignment (one environment variable) costs 4 to 12 times the build CPU.

## The two systems, corrected by measurement

| | Lance vector index (14.0.3, as measured) | Our chain | Measured relation |
| --- | --- | --- | --- |
| Centroids | One level; rows / 8,192, capped at 4,096 (42.0M → 4,096; 19.3M → 2,360; 30.4M → 3,707); k-means on 256 rows per partition, hierarchical 16-way above 256, **no global refinement** | Three levels, spherical e-means over every row, 3 epochs | e-means at 32,768 fits rows better (mean cosine to nearest 0.651 against 0.633 on Wikipedia, 0.815 against 0.803 on MONET) |
| Row to centroid | One partition per row, **by an approximate HNSW search over centroids (ef 15) whenever partitions x dim ≥ 10^6**: 96% (Wikipedia), 76% (MONET), 97.5% (LAION) of rows in their nearest partition | The exact 15 nearest finest centroids | Readable from `auxiliary.idx` / `VectorIndexReader`; exact assignment is an env switch at 4 to 12x the CPU |
| Codes | PQ dim/16 bytes (24 / 48), residual to the partition centroid, transposed per partition; decoded vector's cosine to the true one 0.79 to 0.89 | PQ for the finest centroids, exact rerank of 50 | A map from codes alone loses 4 to 12 points at 15 to 400 |
| Graph | HNSW inside 1M-row partitions (IVF_HNSW_*) | Leiden over the centroid graph | Leiden over the index's partitions is cheap (10 to 24 s) and seed-stable (ARI 0.86 to 0.89) but holds 4 to 10 points fewer of a query's neighbors than over our centroids |
| Positions | None | UMAP or network top, finer levels placed among 15 parents | A UMAP of the index's centroids is enough for the far range |
| Growth | New rows go to a delta segment, merged on optimize; partitions over 32,768 rows split, under 2,048 joined; retrain opt-in | New rows placed among existing centroids | Both hold; splits touch 1 to 3% of a map |

## Wikipedia: every arm beside its cost

Passes = full reads of the vectors after the table exists (the index's own build reads a 20% sample plus one full pass for assignment; counted as 1). CPU and GPU are for the map's own steps on top of a built index unless noted; timings under the load at the time (8 to 12 threads).

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 | Passes | CPU core-h | GPU | Bytes added |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Ref** (L2: e-means 2^15 / 2^18 / 2^20, exact 15, chain) | 95.9 | 85.6 | 66.6 | 43.4 | 22.7 | 13.3 | 18.9 | 13.4 | 11 | 1.4 (placement) | 58 min | 0.5 GB layer + 3 GB levels and ids |
| default index, I0 | 34.4 | 36.5 | 36.7 | 37.5 | 36.4 | 17.6 | 26.3 | 0.0 | 1 | 0 | seconds (UMAP) | 0 |
| default, I1 | 51.1 | 49.9 | 48.0 | 44.2 | 37.1 | 17.9 | 26.4 | 0.6 | 3 | 1.75 | 2 min | 0.5 GB |
| default, I1c (codes only) | 46.3 | 44.9 | 43.5 | 41.1 | 36.6 | 17.7 | 26.2 | 0.3 | 1 | 1.75 | 15 s | 0.5 GB |
| default, N2 | 92.0 | 80.9 | 63.0 | 46.2 | 33.4 | 16.6 | 25.6 | 8.5 | 4 | 12.9 | 2 min | 5.1 GB |
| default, N3 | 92.9 | 80.7 | 62.4 | 45.5 | 32.8 | 16.4 | 25.3 | 10.9 | 4 | 21.0 | 2 min | 2.6 GB |
| default, G1 (our 2^20 under the index) | 95.7 | 67.1 | 44.1 | 35.0 | 28.4 | 15.1 | 23.8 | 13.5 | 5 + ours | 1.4 | ours | 0.5 GB |
| e-means 32,768 index, I1 | 79.1 | 77.9 | 75.6 | 56.6 | 28.2 | 16.1 | 21.4 | 2.7 | 6 | 1.35 | 3 min | 0.5 GB |
| **e-means 32,768, N1x** | 91.8 | 84.6 | 72.4 | 53.4 | 27.2 | 15.7 | 21.4 | 8.9 | 7 | 11.4 | 3 min + 2 min | 5.1 GB |
| e-means 32,768, N1x, fine per 40 rows | 92.8 | 81.4 | 71.5 | 53.3 | 27.1 | 15.7 | 21.4 | 10.9 | 7 | 13.4 | same | 6 GB |

## MONET

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 | Passes | CPU core-h | GPU | Bytes added |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Ref** (M1: e-means 2^15 / 2^18, exact 15, chain) | 98.7 | 94.8 | 88.1 | 68.8 | 50.5 | 39.7 | 36.7 | 13.1 | 9 | 1.3 | 13 min | 0.23 GB layer + 1.5 GB |
| default, I0 | 45.7 | 46.8 | 46.9 | 46.6 | 41.2 | 30.3 | 34.4 | 0.1 | 1 | 0 | seconds | 0 |
| default with exact assignment, I0 | 59.7 | 60.8 | 60.8 | 60.7 | 53.9 | 38.0 | 38.8 | 0.1 | 1 | 0 (build 3.7) | seconds | 0 |
| default, I1 | 74.8 | 73.6 | 71.8 | 68.0 | 54.2 | 38.2 | 38.2 | 2.3 | 3 | 1.6 | 2 min | 0.23 GB |
| default, N2 | 98.4 | 92.0 | 84.8 | 70.8 | 51.5 | 37.0 | 37.4 | 11.9 | 4 | 9.2 | 2 min | 2.9 GB |
| exact assignment, N2 | 98.4 | 92.5 | 85.9 | 72.9 | 53.9 | 38.1 | 38.3 | 12.4 | 4 | 6.7 | 2 min | 2.9 GB |
| e-means 32,768, I1, network top | 96.1 | 95.5 | 92.8 | 73.0 | 56.4 | 44.5 | 37.6 | 6.9 | 6 | 1.5 | 3 min + 33 min (network) | 0.23 GB |
| **e-means 32,768, N1x** (passes) | 98.5 | 96.1 | 91.1 | 68.9 | 49.4 | 38.6 | 35.0 | 12.8 | 7 | 10.9 | 2 min + 2 min | 2.9 GB |

LAION (no reference; same recipe): e-means 32,768 N1x 92.2 / 86.0 / 76.6 / 53.4 / 31.0, B15 12.6 (default index I1: 56.8 / 55.1 / 53.1 / 48.9 / 37.9).

## The cheapest recipe that passes, as steps for a Lance user

It passes on MONET; on Wikipedia and LAION it is the best trade (within 4 points at 15, ahead from 400).

1. **Fit 32,768 spherical e-means centroids** over every row (3 epochs, streamed). Quiet timings: 173 GPU-s on Wikipedia, 128 GPU-s on MONET (about 4 to 7 GPU-s per million rows). 3 passes.
2. **Rescale each centroid to its members' mean** (one pass, 3 min) if the index will also serve search; skip it for a map-only index.
3. **Build IVF_PQ with them**: `ds.create_index('vector', 'IVF_PQ', metric='cosine', num_sub_vectors=dim//16, ivf_centroids=C)`. 197 to 274 s on 12 threads; 1 pass.
4. **Position the 32,768 centroids**: a UMAP of them (seconds), or a small network for a better far range (about 30 GPU-min).
5. **One pass partition by partition** (row lists from `VectorIndexReader.read_partition` or the index file): fit one fine centroid per 64 rows (e-means), place each among its 15 nearest partition centroids.
6. **One more pass**: each row's 15 nearest fine centroids among its 8 nearest partitions' (one GPU pass gives the 8 nearest partitions), placed by micro_source10. 2 passes in steps 5 and 6: 0.56 core-h per million rows at 12 workers.
7. **Store** `x, y, z, leaf, sub, container` on the table with `ds.merge` (vectors not rewritten; about 53 bytes per row as written) and a centroid table (about 50 bytes per row) with its own small index; scalar indexes on the label columns.
8. **Containers** (optional): Leiden over the partitions' 15-NN graph (seconds) and nested Leiden over the fine centroids (16 to 36 min, one thread).

**Per million rows:** about 7 passes, 0.3 (Wikipedia) to 0.6 (MONET) CPU core-hours, 4 to 7 GPU-seconds (plus 4 to 6 s of index build per million on 12 threads), and about 0.1 KB per row beside the index (columns and centroid table), plus about 150 B per row of working files (fine centroids, the rows' 15 nearest fine ids) that can be dropped after placement. New rows: one read of the new rows, 0.25 to 0.5 core-h per million.

## What breaks

- **Coarse partitions.** At the default cap (10,000 rows per partition on Wikipedia, 24,000 at 100M rows) no level inside a partition recovers the middle range; three levels inside (N3) add under 1 point and cost 3.5 hours.
- **Seams.** A row's nearest fine centroids are often in another partition: confining placement to the row's own partition (N1, the true one-pass version) costs 1.7 to 6.5 points at 15; even 8 partitions miss 11 to 14% of the true 15 nearest fine centroids.
- **The near end on text.** 3 to 4 points short at 15 on Wikipedia and LAION, from the in-partition fine fits and the candidate restriction; a denser fine level trades 15 for 100.
- **Lance's approximate assignment.** Lopsided partitions (MONET: up to 708K rows in one, 183 empty), worse I0 maps, worse containers (MONET 79.9% of the true 15 in the container against 89.6% for M1's), 5 points less search recall at nprobes 16. A retrain that crosses the 10^6 line (MONET 1,254 to 2,360 partitions) switches it on and lowered recall by 4.4 points.
- **Reindexing.** A retrain moves 46 to 56% of rows to differently-matched partitions; pass the old centroids back in to keep them (0.1 to 2.9% move).
- **Code-only placement.** From PQ codes alone, 4 to 12 points lower at 15 to 400.
- **Reads for map-shaped queries.** Every row of a container: 270 ms and 590 MB for 133K rows; a box around a map position: 350 ms and 410 MB. The table is not ordered by the map.
- **Releases.** The default IVF_RQ is 8 bits per dimension (as large as float16 vectors); IVF_HNSW_SQ read 0.7 to 4.5 GB per query here; the codebook layout differs from the format document; the flat batch search runs on one core.

## Storage and queries in Lance (P3)

Containers: Leiden over the index's partitions, 145 to 153 groups; sub-containers 2,095 / 2,189. Columns added by merge: 2.2 GB (Wikipedia, 42M rows), 1.0 GB (MONET). Centroid tables: 660K rows, 1.0 GB (Wikipedia); 305K rows, 0.96 GB (MONET). Latencies (median): every row of a container 276 / 186 ms; vector search restricted to a container 52 / 49 ms; rows in a box 347 / 288 ms; the position of a new vector 3.4 / 40 ms, within one fine-centroid gap of the arm's own placement for 91% / 94% of rows.

## Growth (P4)

Half then the rest, on N2 over the default index: no old row moved; new rows within 1 point of old rows at every depth; `optimize_indices()` split 13 (Wikipedia) and 16 (MONET) partitions, joined none, touching 1.2% / 3.4% of old rows and fine centroids; the grown map loses 3.1 / 0.5 at 15 and gains 4.0 / 3.2 at 100 against the map built on all rows at once (its fine level is half as dense). Retrain: 56% / 46% of rows change partition; old centroids passed back: 2.9% / 0.1%. Recall with refinement: within 0.5 points after append and optimize; 2 to 4.5 points lower after retrain.

## Search (P5)

Quiet, R@10 at nprobes 64 with refine 20 (about 15 to 30 ms): Wikipedia default 0.941, Lance 32,768 0.851, ours rescaled 0.891 (0.945 at nprobes 256 against Lance's 0.935); MONET default 0.939, exact-assignment default 0.989, Lance 32,768 0.935, ours 0.894 to 0.900; LAION (SISAP gold) default 0.971, Lance 32,768 0.938, ours rescaled 0.963. Lance's k-means at 32,768 trained in 69 s (Wikipedia) and 152 s (MONET) on a 20% sample on 12 CPU threads; our e-means took 173 and 128 GPU-seconds over every row. The map's own centroid table answers 99% of MONET's top 10 opening 64 global centroids (81 ms, 9 MB) but needs 1,024 on Wikipedia (97%, 870 ms).

## Not tested

- Seeds beyond one for every P2 arm (each took 1 to 4 hours) and beyond two for Leiden; the default index's I0 maps have three (spread at most 0.3 / 1.6 points).
- A network top for the P2 arms (P1 shows it adds 2 to 7 points only at 10,000).
- A 100M-row table; IVF_HNSW_SQ on Wikipedia and LAION; IVF_RQ on LAION; the centroid lookup on LAION.
- A fine level fitted once over each table and then cut by partition (the likely fix for the near end on text).
- Exact-assignment versions of the 32,768-partition indexes.

## Resources

| | Used | Ceiling |
| --- | ---: | ---: |
| GPU-stage hours (lease-held, failures included) | 8.7 | 12 |
| CPU core-hours (systemd accounting of all 71 units, failures and OOM-killed runs included; plus about 3 inline) | about 270 | 400 |
| Disk on `/data2` at the end | 222 GiB under the output folder; 269 GiB free (lowest 247) | floor 300, then 200 from 2:20 PM Eastern (owner) |
| `/data` | nothing large written; 469 GiB free | floor 400 |

Failures: one P2 crash on empty partitions, three out-of-memory kills of N3 (contained by the 60 GB unit cap), a failed search record, a query-step crash on an empty partition (recovered from saved outputs), an HNSW `ef < k` error, one premature score lane stopped by hand. No GPU warning, no kernel `nvidia_uvm` / soft-lockup / GPF line, GPU free memory never under 1 GB.

## Decisions for the owner

1. **Is the on-top recipe good enough to show?** Recommendation: yes, framed honestly. It passes our line on MONET, is ahead of our build from 400 neighbors on all three spaces, and is 3 to 4 points short at 15 on text. Its cost is below our own build in passes and roughly equal in CPU.
2. **Build it as a small library?** Recommendation: yes, small: e-means centroids into `ivf_centroids` (with the rescale), the two partition passes, and the Lance columns and centroid table. Before that, raise the approximate-assignment behavior with Lance; the library should build its index with exact assignment or check for lopsided partitions.
3. **Which dataset to demonstrate on?** LAION 30M: public data, the SISAP gold standard for search, and the recipe holds (92 / 86 / 77 / 53). MONET is the passing internal proof.
4. **Take it to 100M rows or more?** Recommendation: yes, MONET 104M is the natural test (vectors and the reference world exist). Forecast from the per-million costs: about 60 CPU core-hours and 15 GPU-minutes for the map steps, a 160 GB float16 Lance table, and an index build of about 10 to 20 minutes; 32,768 partitions at 104M is 3,200 rows per partition, between the two settings tested here, so check whether 2^16 or 2^17 partitions are needed first.

## Recommended topic-log entries (not written by this run)

- `logs/topics/basemap.md`, 2026-11-20 — "Lance index maps (P0 to P6, G12)": the cheapest passing recipe (e-means 32,768 as `ivf_centroids` + one fine level inside, N1x) passes on MONET, 3 to 4 short at 15 on Wikipedia and LAION; default index maps give only the far range; link this report and the process log.
- `logs/topics/infra.md`, 2026-11-20 — Lance env at `gsv:/data2/latent-basemap-research/lance-maps-20261119/env` (pylance 14.0.3, lancedb 0.41.0, faiss-cpu 1.16.0, h5py; freeze `daf6610d0d94...`); LAION read by memmap of the SISAP HDF5 (offset 647); faiss in spawned workers must run single-threaded (OOM incident); Lance approximate partition assignment (`LANCE_USE_HNSW_SPEEDUP_INDEXING`).
- `logs/topics/embeddings.md`: none needed (no new embeddings; a LAION Lance copy at `gsv:/data2/latent-basemap-research/lance-maps-20261119/tables/laion.lance`, 46.7 GB).
