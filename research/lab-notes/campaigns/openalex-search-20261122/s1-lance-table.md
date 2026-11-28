# S1: the Lance table

Code: `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/s1.py`. Table: `gsv:/data2/latent-basemap-research/openalex-search-20261122/lance/works.lance` (pylance 14.0.3, lancedb 0.41.0, new environment under the output folder). Run 2026-11-22 4:25 to 5:45 PM Eastern.

**Rows and columns.** 18,273,675 rows, 18 fragments:
- ids: `i` (the ruler's row index), `work` (OpenAlex row), `store_row`;
- text and labels: `title`, `doi`, `year`, `type`, `field`, `subfield`, `topic`;
- `vector` (768 × float16, as stored);
- map: `x`, `y`, `z` (the S0 chain map) and `fine` (nearest 2^20 centroid).

Written in 88 s (0.03 core-hours, peak 38 GiB RSS). It takes **28.3 GiB, of which 26.1 GiB are the vectors**.

## Indexes

| Index | How | Wall | CPU core-h | Bytes |
| --- | --- | ---: | ---: | ---: |
| `ivfpq_default` | lancedb `create_index(vector_column_name='vector', index_type='IVF_PQ')`, nothing else set: 2,230 partitions (rows / 8,192), PQ48 × 8 bits, L2 | 147 s | 0.46 | 965 MB |
| `ivfpq_e15`, Lance assigns the rows | 32,768 chain 2^15 centroids rescaled to their members' mean, `ivf_centroids`, `LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled` | **stopped after 66 min, unfinished** | **13.8** | |
| `ivfpq_e15`, partitions passed in | the same centroids plus exact L2 partitions computed on the GPU (64 s under the lease), `precomputed_partition_dataset` | 117 s (+ 20 s writing the partition file) | 0.32 | 1,015 MB |
| BITMAP field / subfield / topic | `create_scalar_index` | 3 to 5 s each | < 0.01 | 24 / 37 / 43 MB |
| BTREE year | | 3 s | < 0.01 | 81 MB |
| full text, title | lancedb `create_fts_index('title', use_tantivy=False)` | 110 s | 0.09 | 571 MB |

The second vector index lives on a hard-link clone of the table (`clone-ivfpq_e15.lance`; no vector bytes copied), so each search uses the index under test. The clone has the same four scalar indexes.

## Row assignment

| Index | Rows in their nearest partition (20,000-row sample, exact L2 to the stored centroids) | Partition sizes min / median / max, empty |
| --- | ---: | --- |
| default | **97.6%** (Lance's HNSW assignment at ef 15: partitions × dim = 1.7M ≥ 10^6) | 0 / 8,087 / 18,905, 2 empty |
| ours | 99.995% (exact, given) | 7 / 527 / 3,115, 0 empty |

- At 768 dimensions the customer default puts 2.4% of rows outside their nearest partition. That is a smaller share than on the image data, but it is not zero.
- **Rescaling changes the assignment.** Under Lance's L2 rule, the member-mean centroids (median norm 0.65) place 10.7% of rows in a different partition from the cosine-nearest unit centroid.

## Why the second index took 53+ minutes when the default took 147 s

- **The step was the exact assignment.** The same index with the partitions passed in took 117 s at 0.32 core-hours. That run does the same PQ training, encoding and write, so the 66 minutes (13.8 core-hours) were Lance's exact assignment of 18.27M rows to 32,768 centroids on the CPU.
  - That is 9.2 × 10^14 multiply-adds through Lance's brute-force L2 kernel. The trainers benchmark found that kernel 3 to 4 times slower than BLAS at large k × d.
  - The default index never does this. Its 2,230 partitions are assigned approximately, by HNSW at ef 15.
- **The fix:** compute the partitions outside Lance and pass them in. The GPU did it in 64 s; a BLAS pass on the CPU would take an estimated 15 to 25 core-minutes.
  - Lance's own exact path is only practical for small partition counts.
  - The cost table carries both costs. For 125M it uses the GPU pass plus 117 s scaled by 6.85.
