# S3: search through Lance

Code: `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/s3.py`; structural counts in `s4t.py lance`. Per-query results: `gsv:/data2/latent-basemap-research/openalex-search-20261122/s3/` (`example-*.npz`, `typed-*.I100.npy`, `filtered-*.I100.npy`).

**Setup:**
- Truth is exact cosine on unit float32 rows within the 18,273,675 works (`exact.py`); it agrees with Q19's truth on 99.993% of top-15 ids, the rest being ties.
- Recall sweeps use the first 1,024 development queries.
- **Latency:**
  - One query at a time, 8 Lance threads, 500 queries per setting. Each value is the median of three repeats.
  - Each repeat started only after other processes used under 1 core in three consecutive 3-second readings (/proc counters). Background before each repeat was 0.16 to 0.97 cores.
  - Measured 2026-11-22 7:10 to 9:10 PM Eastern, after the other agent's world build had gone quiet; the lane waited whenever it was not.

## 1. By example (no encoder)

| Index, nprobes, refine 20 | works scanned | partition recall@10 | recall@10 | recall@100 | warm p50 / p95, k=10 | k=100 | cold p50 / p95, k=10 | disk read per cold query |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| default, 16 | 131K | 0.925 | 0.896 | 0.858 | 4.5 / 5.8 ms | 17.1 / 19.9 ms | 14.0 / 15.6 ms | 13.4 MiB |
| default, 32 | 260K | 0.961 | 0.921 | 0.897 | 6.0 / 6.3 ms | 16.4 / 17.6 ms | | |
| default, 64 | 516K | 0.981 | 0.933 | 0.915 | 9.1 / 9.6 ms | 19.0 / 20.6 ms | 25.3 / 27.4 ms | 36.2 MiB |
| default, 128 | 1.03M | 0.991 | 0.935 | 0.923 | | | | |
| ours (2^15 member means), 32 | 20K | 0.928 | 0.881 | 0.865 | 10.0 / 10.3 ms | 18.8 / 19.3 ms | 62.7 / 65.9 ms | 52.5 MiB |
| ours, 128 | 78K | 0.976 | 0.900 | 0.911 | 15.9 / 17.5 ms | 24.9 / 26.7 ms | 70.4 / 73.1 ms | 57.5 MiB |

Without refine (PQ48 distances only), recall@10 stops at 0.51 to 0.52 (default) and 0.47 to 0.49 (ours) whatever nprobes. Refine 5 gives 0.78 to 0.83. The full sweep (nprobes 8 to 128 × refine none / 5 / 20) is in `s3/example-<index>.json`.

- **Lance's recall is capped by PQ48 plus a refine of 200 rows, not by the partitions.** Partition recall reaches 0.99 at nprobes 128, but recall@10 flattens at 0.935.
- **Our 32,768 centroids give higher partition recall per work scanned** (0.928 at 20K works against the default's 0.925 at 131K). The default still has higher recall per probe, and its warm latency is lower, because Lance's per-partition overhead dominates at 32,768 small partitions.
  - Cold, ours reads 50+ MiB per query against 13 to 36 MiB for the default. That is more than its scanned rows' codes (about 1 to 4 MiB), so most of a cold read is probably index structures loaded on open: 32,768 centroids at 768 × 4 B are 100 MB. This was not broken down.
- Cold opening the dataset takes 0.5 to 3 ms. The cold disk bytes are reads from the page-cache-dropped index and table files.

## 2. Typed queries and the label proxy

745 queries: the 245 subfield names and 500 topic names (sampled from topics with ≥ 100 works), encoded with the `query: ` prompt. Lance at nprobes 32, refine 20.

| | default | ours, nprobes 32 |
| --- | ---: | ---: |
| recall@10 / @100 against exact | 0.708 / 0.584 | 0.728 / 0.603 |
| partition recall@10 (structural) | 0.743 | 0.749 |
| warm p50 / p95, k=10 | 6.0 / 6.3 ms | (nprobes 128: 13.5 / 15.2 ms) |

**Typed queries reach their true neighbours less well than documents do** (0.71 against 0.92 at the same setting). Query-prompt vectors sit away from the document vectors, so their nearest neighbours fall outside the few partitions nearest the query. At equal works scanned the default's partitions are the worst place for them (S4).

**Label proxy.** The share of the top 10 / 100 results carrying the query's own label. Three comparisons:
- the same share among the exact top results;
- the same share among a random paper-of-that-label's own exact 10 / 100 neighbours (by example);
- the label's base rate.

| Query | top 10, Lance default | top 10, exact | random paper's 10 neighbours | top 100, Lance | top 100, exact | random paper's 100 | base rate (median) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| subfield name | 22.9% | 23.5% | 39.2% | 20.8% | 20.1% | 33.9% | 0.24% |
| topic name | 41.1% | 40.8% | 28.4% | 35.2% | 35.7% | 22.3% | 0.017% |

- **A topic name finds its topic's works better than a paper of that topic finds its own topic** (41% against 28% of the top 10, 2,400 times the base rate). Topic names are specific phrases and match titles and abstracts directly.
- **A subfield name finds its subfield less well than a paper does** (23% against 39%). Subfield names are broad ("Organic Chemistry", "Surgery") and land on papers about the term, which are often labelled with neighbouring subfields.
- Lance's approximation does not change these shares; Lance and exact agree within 1 point.
- Typed search works for specific phrases and is weaker for one- or two-word category names, which a search box should route to the label filter instead.

## 3. Filtered (prefilter, scalar indexes present)

The typed queries restricted to: the label's field; its own subfield (topic queries) or itself (subfield queries); and years 2015 to 2020. Recall is against filtered exact truth.

| Filter (median selectivity) | default recall@10 / @100 | ours | default warm p50 / p95 | ours |
| --- | --- | --- | --- | --- |
| field (5.9%) | 0.717 / 0.610 | 0.722 / 0.616 | 22.0 / 27.3 ms | 20.5 / 21.9 ms |
| subfield (0.5%) | 0.717 / 0.633 | 0.700 / 0.612 | 18.2 / 22.1 ms | 19.0 / 20.6 ms |
| year range (22.7%) | 0.688 / 0.583 | 0.691 / 0.581 | 69.5 / 72.9 ms | 62.6 / 65.9 ms |

- Prefiltering keeps recall at the unfiltered level and returns a full 100 for 95 to 100% of queries.
- It costs 3 to 4 times the unfiltered latency (field and subfield), and 11 times for the year range, which is the least selective filter and has a BTREE rather than a bitmap index.

## 4. Keyword search on titles

Known-item test: 2 to 4 consecutive words of a random work's title (300 works; 293 had at least 2 words of 4+ letters).

| | |
| --- | --- |
| work in the top 10 | 62.1% |
| full-text p50 / p95 | 3.1 / 11.6 ms |
| keyword then neighbours: the first hit's stored vector as the query (no encoder) | 9.4 / 13.2 ms more |
| total p50 | 12.5 ms |

The misses are mostly fragments shared by many titles ("Fifth Annual", "Imposed Using"). Keyword-then-neighbours is a working no-encoder path to the map.
