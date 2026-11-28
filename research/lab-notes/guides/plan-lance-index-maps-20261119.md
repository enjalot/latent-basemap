# Plan: maps built on top of a Lance vector index

Written 2026-11-19. **Approved by the owner; started 2026-11-19 evening, in parallel with the MONET 104M build** (`plan-monet-100m-world-20261119.md`), which has finished its GPU work. The two runs share the GPU through the lease and share `/data2`; the MONET run has priority on both.

**Why.** LanceDB's customers hold very large indexed vector tables. If a stable map can be made from what a Lance index already contains, with a small addition and few passes over the data, that is an efficient way to offer mapping and exploration on those tables. This plan measures how far an existing index gets you, what the cheapest addition is, what it costs, and where the result should live so that it sits on top of Lance and does not replace it.

**What the owner should be able to say at the end.**
1. What a Lance IVF index and our centroid chain have in common, and what each has that the other lacks.
2. How good a map is when it is built only from an index, and how much each added piece buys.
3. Whether e-means and Leiden can run as a further level inside the index's partitions, and what that costs against fitting them over the whole table.
4. Whether our centroids can serve as the index's own partitions without hurting search.
5. What happens to the map when the table grows.
6. The cost of all of it: time, passes over the vectors, bytes added beside the index, bytes per lookup.

## The two systems, as understood before any experiment

| | Lance vector index | Our chain |
| --- | --- | --- |
| Centroids | One level of k-means partitions, trained on a sample (256 rows per partition) | Three levels, spherical e-means over every row, 3 epochs |
| Row to centroid | One partition per row | The exact 15 nearest finest centroids per row |
| Codes | PQ, scalar or RaBitQ for every row | PQ for the finest centroids only, exact rerank on a shortlist of 50 |
| Graph | Optional HNSW inside a partition | Leiden over the centroid neighbor graph, for containers |
| Positions | None | A network or UMAP for the coarsest level, each finer level placed among 15 parents |
| Growth | New rows go to existing partitions; retraining is opt-in | New rows are placed among existing centroids |

### Versions and what the source says (read 2026-11-19)

- **Releases.** The latest are pylance 14.0.3 (2026-11-15) and lancedb 0.41.0 (2026-10-29). The copies in the latent-scope environment are a year old (pylance 0.39.0 from 2025-11, lancedb 0.30.1). The plan pins the latest releases in its own environment and leaves latent-scope's alone.
- **Source.** Both are open source (Apache 2.0). Shallow clones for reading are at `gsv:/data2/src/lance-read/` (`lance-format/lance` at `5efc717`, version 15.0.0-beta.25; `lancedb/lancedb` at `3e712f5`, which pins that Lance). What follows is from that source, so a released 14.x may differ; P0 checks each point by building an index.

| Question | What the source says | Where |
| --- | --- | --- |
| Default partition count | rows / target partition size, **capped at 4,096**. The comment: "to avoid slow KMeans clustering, bump it once we have better clustering algorithms" | `rust/lance-index/src/vector/ivf/builder.rs`, `recommended_num_partitions` |
| Target partition size | 8,192 rows for `IVF_PQ` and `IVF_SQ`; 4,096 for `IVF_FLAT` and `IVF_RQ`; 1,048,576 for the HNSW kinds | `rust/lance-index-core/src/lib.rs` |
| Training | k-means on a sample of 256 rows per partition, up to 50 iterations, tolerance 1e-4. Above 256 centroids it is hierarchical (each node split 16 ways) with a global refinement after. An optional balance term. A streaming mode that compresses chunks into a weighted coreset | `rust/lance-index/src/vector/kmeans.rs`, `ivf/builder.rs` |
| Growth without retraining | Not frozen. `optimize` splits any partition over 4 times its target size and joins any under a quarter of it | `rust/lance-index/src/lib.rs` (`MAX_PARTITION_SIZE_FACTOR`, `MIN_PARTITION_SIZE_PERCENT`), `rust/lance/src/index/vector/ivf.rs` |
| Reading the model | `centroids()`, `get_ivf_model()`; `lance.indices.IndicesBuilder` has `train_ivf`, `train_pq`, `assign_ivf_partitions`, `transform_vectors` (writes a partition id and PQ code per row id) | `python/python/lance/dataset.py`, `indices/builder.py` |
| Supplying a model | `create_index(ivf_centroids=..., pq_codebook=..., precomputed_partition_dataset=...)`; an explicit `num_partitions` is still accepted and is not capped | same |
| LanceDB's docstring | Says the default partition count is the square root of the rows. LanceDB's Rust code computes no count of its own and passes none to Lance, so the Lance rule above should be what runs | `python/python/lancedb/index.py`, `rust/lancedb/src/index/vector.rs` |

**What this means for the plan.**

- **A default index is very coarse.** With the cap, the spaces here get about 10,200 rows per partition (Wikipedia, 4,096 partitions), 8,192 (MONET, about 2,360) and 8,192 (LAION, about 3,660). A 100M-row table gets about 24,000 rows per partition and a 1B-row table about 244,000. Our finest level is one centroid per 40 to 100 rows. So an index-only map can hold only the broad layout, and the level inside partitions (P2) is the piece that is missing.
- **Their cap exists because their k-means is slow at high counts.** e-means was built for exactly that. Fitting 32,768 or more partitions with e-means and passing them in as `ivf_centroids` is a contribution in the other direction, and P5 measures what it does to search.
- **Growth can change partitions even without retraining,** through splits and joins. P4 measures those, not only a full retrain.
- **Still to confirm by building one:** that the released version behaves as this source does, the keys of `index_statistics`, and whether float16 vectors are indexed as they are.

## Spaces

| Space | Rows | Vectors | What already exists |
| --- | ---: | --- | --- |
| Wikipedia, MiniLM | 41,963,755 | 384-d float16 | L2's network-free build and scores (95.9 / 85.6 / 66.6 / 43.4 / 22.7 at 15 / 100 / 400 / 2,000 / 10,000), 4,096 development queries, exact truth (`l/l2/wiki-minilm/`) |
| MONET pool | 19,334,153 | PCA-768 float16 (DINOv2) | M1's chained map (98.7 / 94.8 / 88.1 / 68.8 / 50.5), the head network's map (79.4 / 79.0 / 78.2 / 74.5 / 59.4), queries, truth, containers, leaves (`m/hunt-monet/`) |
| LAION, CLIP | 30,000,000 | 768-d | The SISAP challenge files with 10,000 public queries and their gold-standard neighbors (`gsv:/data/embeddings/laion2b-en-clip768v2-sisap/`). Used for search recall in P5; a map only if time allows |

The existing queries, roles and truth are reused unchanged, so every new map is scored against numbers already on record. Development queries only. Nothing sealed is opened.

## Steps

Code in `gsv:~/code/latent-basemap/experiments/lance_maps_20261119/`. Outputs in `gsv:/data2/latent-basemap-research/lance-maps-20261119/`. Records in `latent-labs/research/campaigns/lance-maps-20261119/`.

### P0. Setup and what the index exposes (CPU, hours)

- A pinned environment with pylance 14.0.3 and lancedb 0.41.0 (or the newest release that day); record versions and the package list hash. Read the installed signatures; do not trust the docs for parameter names. Check each row of the source table above against a real index.
- Write a literature note on the Lance vector index (format, IVF training, quantizers, segments, `optimize_indices`) in `research/markdowns/`.
- Convert each space to a Lance dataset with a row id column that maps back to our row order. Use float16 vectors if the index accepts them; otherwise float32, and say so. Forecast storage first.
- Build the index a customer would have: `IVF_PQ`, cosine, every other setting left at its default. Record what it chose (partition count, sub-vectors, sample size), build time, CPU and memory, and index bytes. Three seeds if a build is under an hour.
- Establish, by reading them out: the centroids; each partition's row list; each row's PQ code; whether partition membership is exposed or must be recomputed.
- Build a second index with the partition count set to 32,768 (our coarsest level's size), so later steps can separate "what the default gives" from "what a map-friendly setting gives". Build it twice: once trained by Lance, timing how long its k-means takes above the 4,096 cap, and once with centroids fitted by e-means and passed in.

**Stop and report at once** if centroids or partition membership cannot be read from an index in the pinned version. Everything after depends on it.

### P1. A map from the index alone (item 1)

For Wikipedia and MONET, on both index settings. Positions for the partition centroids come two ways, as in L1: a UMAP of the centroids (no training), and a small network trained on the centroids (about 25 GPU-minutes).

| Arm | How a row gets its position | What it tests |
| --- | --- | --- |
| I0 | At its partition's centroid | The floor: the index with nothing added |
| I1 | Among its 15 nearest partition centroids (`micro_source10`), from its stored vector | The index plus one cheap pass |
| I1c | The same, from the row's PQ code, without reading the vector | Whether a map can be made from the index files alone |
| Ref | Our existing build | Already scored |

Scores for every arm: the wider score at 15 / 100 / 400 / 2,000 / 10,000, shares at 0.1% and 1%, B15, with paired intervals against Ref.

### P2. e-means as a further level inside the index (item 1, the main experiment)

The idea: a partition is a few thousand neighboring rows, so it can be read once, held in memory, given its own fine centroids, and its rows placed, all in one visit. That would turn our several full passes into one pass that runs partition by partition and in parallel.

| Arm | Fine level | Row placement |
| --- | --- | --- |
| N1 | e-means inside each partition, one centroid per 64 rows | Among the 15 nearest fine centroids of its own partition only |
| N1x | Same centroids | Among the 15 nearest fine centroids across its 8 nearest partitions |
| N2 | Two levels inside each partition (one per 1,024 rows, one per 64) | As N1x |
| G1 | Our way: the fine level fitted over the whole table, chained under the index centroids | Exact 15 nearest over all fine centroids |

- N1 against N1x measures the seams at partition edges. N1x against G1 measures what fitting inside partitions loses against fitting globally. N2 against N1x measures whether a middle level is needed when partitions are large.
- Each fine centroid is placed among its 15 nearest centroids of the level above, as in the working chain.
- Record, for every arm: wall time, CPU core-hours, GPU time if any, the number of full passes over the vectors, peak memory, and bytes written.

**Pass.** An arm is "as good as ours" if it is within 2 points of Ref at 15, 100, 400 and 2,000 neighbors on both spaces. Name the cheapest arm that passes. If none does, report the best trade and which piece is missing.

### P3. Leiden inside the index, and where the results live (item 1)

- **Containers.** Leiden with the balance rule over the neighbor graph of the partition centroids, target 150. Sub-containers at about 2,048: nested Leiden over the fine centroids of P2's named arm. Compare with the existing containers (Q10's rule on Wikipedia; M1's on MONET): share of a query's true 15 in its container, size spread, seed agreement.
- **Stored in Lance, beside the index.**
  - A centroid table (id, level, parent, partition, vector, x, y, z, container), with its own small vector index. Placing a new row is then one Lance query on this table plus the placement rule.
  - Row columns added to the customer's table without rewriting the vectors: x, y, z, leaf, sub-container, container, with a scalar index on the container columns.
- **Demonstrate the queries a product would run,** with latency and bytes read: everything in one container; vector search restricted to a container; the rows around a map position; the position of a new vector.
- **The reverse direction.** Build a Lance index with our 2^15 centroids passed in as its partitions (`ivf_centroids`), so a map cell and a search partition are the same thing. P5 measures whether search suffers.

### P4. Growth (item 2)

On Wikipedia and MONET, with P2's named arm:

1. Index and map a random half of the rows.
2. Append the other half and run `optimize_indices` without retraining.
3. Place the new rows from the existing centroids. Check that no old row moved.
4. Score old rows and new rows separately, against a map built on all rows at once.
5. Count the partitions that `optimize` split or joined during the append, and which rows changed partition because of it. A split replaces one centroid with several, so the levels fitted inside that partition must be refitted; measure how much of the map that touches.
6. Then retrain the index, and measure how far the partitions moved: the share of rows that change partition, and how far a retrained centroid is from its nearest old one. This says what a customer's routine reindex does to a map, and whether old centroids can be passed back in to prevent it.

Search recall is measured before the append, after it, and after the retrain.

### P5. Lookup as search (item 3)

On LAION 30M with the SISAP gold standard, and on Wikipedia and MONET with our exact truth. Recall at 10 and at 100, against bytes read, vectors reranked, and CPU latency per query:

| System | Settings swept |
| --- | --- |
| Lance `IVF_PQ`, default training | probes, refine factor |
| Lance `IVF_PQ` with our centroids as partitions | probes, refine factor |
| Lance `IVF_PQ` at 32,768 partitions, trained by Lance and by e-means | probes, refine factor; also the training time of each |
| Lance `IVF_HNSW_SQ` and `IVF_RQ`, defaults | the documented search effort settings |
| Our centroid lookup extended to return rows (members of the nearest fine centroids, reranked) | shortlist size, centroids opened |
| P2's named arm, the same way | shortlist size, centroids opened |

This answers two things: whether using map centroids as index partitions costs search quality, and whether the map's own centroid table could answer nearest-neighbor queries well enough to matter.

If the ceilings allow, build P2's named arm on LAION 30M and score it with the wider score, as a third kind of data.

### P6. The report

One page per step as it ends, then a final report with:

- the relationship table above, corrected by what was measured;
- one table per space: every arm's scores beside its time, passes over the data, and bytes;
- the cheapest recipe that passes, written as steps a Lance user could follow, with what it adds to their table and what it costs per million rows;
- what breaks: seams, coarse partitions, reindexing, code-only placement;
- what was not tested.

**Gate G12 (stop and report).** Decisions for the owner: whether the on-top recipe is good enough to show; whether to build it as a small library; which dataset to demonstrate it on; and whether to take it to a table at 100M rows or more.

## Cost and ceilings

| | Forecast |
| --- | --- |
| Storage | Lance copies of the vectors are the bulk: about 32 GB (Wikipedia) and 30 GB (MONET) at float16, twice that at float32; LAION 44 to 92 GB. Indexes, centroid tables and maps: about 20 GB. |
| GPU | Scoring passes of minutes each, two small networks per space, the G1 arm's global fit: about 6 GPU-hours. Lance index builds run on the CPU, as a customer's would. |
| CPU | Index builds (not timed here yet), e-means inside partitions, placements, Leiden. |

**Ceilings:** 12 GPU-stage hours, 400 CPU-core hours, 200 GiB of new storage, keeping 300 GiB free on `/data2` and 400 GiB on `/data`. `/data2` has 540 GiB free today and the MONET 104M build will use up to 150 of it, so this plan cannot start at float32 on all three spaces until that build's 130 GB vector copy is deleted or moved to `/archive`. Forecast in P0; if a space does not fit, do LAION last and say what was skipped.

**GPU rules** as in the recovery: the lease, the fail-closed wait, the 26 GiB torch cap, one GPU job at a time, stop and report at under 1 GB free.

## Risks and things not known

- **A default index is coarse** (thousands of rows per partition, see the source table). I0 and I1 will show the broad layout only, and most of the value is in P2. That is still the honest picture of a customer's index.
- **Float16 vectors and cosine in Lance** are assumed to work as they do in our code. P0 checks the index's own exact search against ours on 1,000 queries before anything is built on it.
- **The source read is ahead of the latest release** (15.0.0 beta against 14.0.3). The plan pins the release, reports it, and checks every source claim by building an index.
- **A Lance index build at 42M rows has not been timed on this machine.**
- **Placement from PQ codes (I1c) may be poor.** If so, a map needs the vectors, which a Lance table always holds, at the cost of reading them once.
- **These are spaces we have studied.** LAION is the only fresh one, and only if it fits.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-lance-index-maps-20261119.md
steps P0 to P6, and stop at gate G12.

Read first: that plan; part-l-l1-learning.md, part-l-l2-learning.md,
m1-learning.md, j1-learning.md and i1-learning.md in
latent-labs/research/campaigns/basemap-ruler-20261109/; lit notes 0309 and
0281; and the standing rules at the end of
guides/plan-basemap-ruler-and-reference-layer-20261109.md.

Reuse the existing queries, roles and truth for Wikipedia (l/l2/wiki-minilm)
and MONET (m/hunt-monet). Development queries only.

P0 first. If centroids or partition membership cannot be read from a Lance
index in the pinned version, stop and report before doing anything else.

Ceilings: 12 GPU-stage hours, 400 CPU-core hours, 200 GiB new, keeping
300 GiB free on /data2 and 400 GiB on /data. Forecast storage in P0 and
before each Lance copy. Lance index builds run on the CPU with default
settings unless a step says otherwise.

GPU: every job under the lease with the fail-closed wait and the 26 GiB
torch cap; one GPU job at a time; long jobs through systemd-run --user; stop
and report at under 1 GB free while allocating or on any nvidia_uvm, soft
lockup or general protection kernel line.

For every arm record wall time, CPU core-hours, GPU time, full passes over
the vectors, peak memory and bytes written, beside its scores. Score every
map at 15, 100, 400, 2,000 and 10,000 neighbors and at 0.1% and 1%.
Three seeds where an arm has randomness and a build is under an hour.

Write a learning page as each step ends, log entries, local commits by path,
no push. Nothing is uploaded or published.
```
