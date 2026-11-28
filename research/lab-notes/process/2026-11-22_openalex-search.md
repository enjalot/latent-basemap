# 2026-11-22: OpenAlex search map on 18.27M works (Lance against our centroid search)

**Machine:** GSV
**Plan:** `guides/plan-openalex-search-map-20261122.md` (S0 to S6 with S5b; stopped at the gate)
**Pages:** `research/campaigns/openalex-search-20261122/` (s0 to s6, s5b)
**Assets:** `gsv:/data2/latent-basemap-research/openalex-search-20261122/` (Lance table `lance/works.lance`, own-search files `s4/tree/`, per-query results, ledgers); code `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/`; prototype `http://gsv.local:8815/`

Times are UTC; the pages use US Eastern.

## 2026-11-22

- 21:05 Started. A new environment under the output folder (pylance 14.0.3, lancedb 0.41.0, torch 2.15 CPU, sentence-transformers 6.3). The October env was used read-only (via `envrun.sh`) for the ruler code, the GPU steps and E3's clustering code. Disk forecast 48 GiB against the 45 ceiling: own-search rerank vectors set to int8, then int4.
- 21:08 to 21:24 S0: the chain's row layer rebuilt from the kept Q25 artifacts; the scores reproduce exactly (every per-query value equal).
- 21:25 to 21:34 S1: table written in 88 s (28.3 GiB); default IVF_PQ in 147 s (2,230 partitions, 97.6% of rows in their nearest partition). 2^15 centroids rescaled to their member means on the GPU (104 s). Exact dev truth in 3.5 min.
- 21:31 to 22:37 The second index with Lance assigning the rows exactly (`LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled`) ran 66 min at 12 cores, 13.8 core-hours, and was stopped. GPU exact L2 partitions (64 s) plus `precomputed_partition_dataset` built it in 117 s.
- 22:00 Coordinator: compare own search and Lance at equal work (works scanned, bytes, requests), extend levels and N, separate partition loss from code loss, and count requests for contiguous layouts. The own search was redone as one nested tree layout (2^15 / 2^18 / 2^20 contiguous) and simulated at equal work. The first 2^20-only sweep was stopped and kept as a partial log.
- 22:27 Disk at 48 GiB: the 2^20-ordered int8 file was replaced by the tree-ordered int4 file.
- 22:38 to 23:31 S5 maps (2D UMAP chain: 95.0 / 84.9 / 68.8 / 36.4 / 18.8) and S5b clusters (E3's recipe on 2^20 nodes: 152 / 139 containers, true-15 77).
  - E3's code was imported read-only. A name clash with its `common.py` was fixed by appending its path; bytecode writes were turned off; the hunt-lab-tiles repository was not modified.
- 23:31 to 03:10 Latency phase on a quiet machine. Every measurement waited for other processes to use under 1 core; it waited about 1 h in total while the other agent's world build was busy.
  - Fixed on the way: string arguments; a shared HTTP connection across threads.
  - Found: the stock LAN server (`:8800`) stalls 41 ms per keep-alive range request (Nagle against delayed ACK). It was measured both ways, using a no-Nagle copy of its handler on `:8814` (stopped afterwards).
- 00:02 Cluster columns merged into the Lance table (version 8). Prototype started on `:8815` and checked in headless Chromium at two widths; a side-panel overflow was fixed.
- 03:10 Regenerable intermediates deleted (old 2^20 lookup files, the S5b node array); 43 GiB at the end.
- Totals: GPU 0.05 of 1 stage-hours; CPU about 32 of 40 core-hours; disk peak about 49 GiB (over the 45 ceiling for about five hours), 43 at the end. No money, nothing uploaded.
