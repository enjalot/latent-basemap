# S0: inputs, disk and the rebuilt map

Plan: `latent-labs/guides/plan-openalex-search-map-20261122.md`. Code: `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/` (`s0.py`). Outputs: `gsv:/data2/latent-basemap-research/openalex-search-20261122/s0/`. Run 2026-11-22 4:07 to 4:24 PM Eastern.

## Inputs (read-only)

- Vectors: `gsv:/data/openalex-denseon/20261012T073823Z/candidate-pool/embeddings.f16.npy` (24.26M × 768 float16). The population is Q19's 18,273,675 store rows (`ruler-20261109/i/q19/rows.i64.npy`).
- Metadata: `candidate-pool/metadata/*.parquet` (502 files: title, doi, year, type, field, subfield, topic, store_row). The parquet schema records the embedding contract: `lightonai/DenseOn` revision `cb9947eb…`, document prompt `document: `, query prompt `query: `, input `title + ' ' + abstract`, L2-normalized.
- Map: the Q25 chain c20-18-15 (`ruler-20261109/q25/openalex-chain/`: 2^20 world positions, parents, d50 query positions), each row's saved 15 nearest 2^20 centroids (`i/q19/top15-k20.i32.npy`), queries and truth (`i/q19/context.npz`, 4,096 dev queries, exact top 32).

## Rebuilt row positions

The chain's row layer was deleted in the 2026-11-22 cleanup. It was rebuilt with `q19.place` (micro_source10, radius 0.45, 12 processes) from the kept world and the saved top-15 ids; nothing needed for the rebuild was among the deleted files.

| | 15 | 100 | 400 | 2,000 | 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q25 chain (kept per-query scores) | 95.4 | 85.1 | 69.7 | 42.7 | 24.0 |
| rebuilt | 95.4 | 85.1 | 69.7 | 42.7 | 24.0 |

- **Exact reproduction**, not only within 0.1: every per-query wider-score value and every per-query R1 score (votes, topic agreement, B15, R0.1%) differs by 0.0, and the queries' 15 nearest map rows are identical.
- Cost: placement 542 s wall at 12 processes, score and wider score 428 s. Output `s0/chain/layer-k20.f32.npy` (209 MiB).

## Disk forecast (GiB, before building)

| Output | GiB |
| --- | ---: |
| Lance table: vectors, float16 | 26.1 |
| Lance table: other columns | about 2.2 |
| Two IVF_PQ indexes | about 1.9 |
| Scalar and full-text indexes | about 1.5 |
| Own search: PQ32 codes, ids, labels by centroid | 0.7 |
| Own search: rerank vectors, **int8** by centroid | 13.1 |
| Map positions, 2D map, sample, prototype, clusters | about 1.5 |
| Environment (CPU torch, Lance) | 1.8 |
| **Total** | **about 48** |

The forecast is over the 45 GiB ceiling by about 3 GiB if every estimate holds. The own search stores its rerank vectors as int8 (one scale per dimension) because float16 would add 26 GiB; the int8 cost is measured (S4). The second Lance index lives on a hard-link clone of the table (no vector bytes copied). If actual use approaches 45 GiB, the second IVF_PQ index and its clone metadata are dropped after their measurements. Free at the start: 242 GiB on `/data2`, 467 GiB on `/data`.
