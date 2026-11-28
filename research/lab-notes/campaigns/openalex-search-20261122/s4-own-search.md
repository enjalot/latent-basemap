# S4: our own centroid search from static files

Code: `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/`:
- `s4t.py`: tree layout, equal-work simulation, Lance's structural points;
- `s4h.py`: the range-reading client;
- `rangeserve.py`: the no-Nagle server;
- `s4.py`: the first, 2^20-only version.

Outputs: `gsv:/data2/latent-basemap-research/openalex-search-20261122/s4/` (`tree/` files, `tree-sim-*.json`, `lance-points-*.json`, `equal-*.md`, `http-*.json`).

## Layout: one file set serves every level

Each row's cell is its nearest 2^20 centroid. Each 2^20 centroid's parent is its nearest 2^18, and each 2^18's parent its nearest 2^15: the chain's saved parents, exact cosine. Rows are stored sorted by (2^15 ancestor, 2^18 ancestor, 2^20 cell), so a node at any level is one contiguous byte range of every file.

| File | per work | 18.27M | 125M (× 6.85) |
| --- | ---: | ---: | ---: |
| `blocks.bin`: id u32, PQ32 code (Q19's pq32, fitted on 500K population rows), labels (field, subfield, topic, year) | 43 B | 786 MB | 5.4 GB |
| `vec-i4.bin`: rerank vectors, int4 with one scale per dimension (dequantized cosine 0.983) | 384 B | 7.0 GB | 48 GB |
| int8 alternative (cosine 0.99995; built in the first version, then deleted for the disk ceiling) | 768 B | 14.0 GB | 96 GB |
| lookup: 2^15 centroids float16 + node offsets | | 49 MB | 49 MB at the same level |
| lookup: 2^18 / 2^20 centroids float16 | | 389 MB / 1.55 GB | |

The tree costs some partition recall: at 2^15, rows grouped by their 2^20 cell's ancestor have 4 to 5 points lower partition recall@100 than rows grouped by their own nearest 2^15 centroid, at equal works (0.604 against 0.659 at N = 4, 0.902 against 0.936 at N = 64; `tree-flat15.json`).

## Equal-work comparison with Lance (1,024 dev queries, by example)

The x-axis is works scanned. Lance's points come from its own partitions: its centroids and its row assignment exported from the index, nprobes nearest by L2.

**Bytes and requests for Lance are structural**: works × (48 B PQ code + 8 B row id) for the probed partitions, plus k × refine × 1,536 B for the refined float16 rows, and requests = probed partitions + refined rows (an upper bound; adjacent rows may coalesce). Measured cold disk reads (S3) were 13 MiB at nprobes 16 and 36 MiB at 64, against 7.3 MB and 28 MB structural.

**Own-search columns:**
- partition recall = exact scoring of every opened work;
- then PQ32 scoring and an exact rerank of the best 1,600 (rerank from the stored float vectors), or an int4 rerank;
- requests = one per opened node (in brackets: contiguous runs in tree order) + rerank ranges.

| Setting | works scanned | partition recall@10 | recall@10 | own: int4 rerank | MB fetched | range requests |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| own 2^20, N 64 | 2,372 | 0.911 | 0.908 | 0.823 | 0.68 | 64 (48) + 430 |
| own 2^18, N 64 | 6,145 | 0.902 | 0.894 | 0.811 | 0.84 | 62 (44) + 942 |
| own 2^20, N 256 | 8,655 | **0.968** | **0.953** | 0.851 | 0.94 | 256 (178) + 1,097 |
| Lance ours, nprobes 16 | 10,207 | 0.891 | 0.857 | | 0.84 | 16 + 200 |
| own 2^15, N 32 | 20,467 | 0.899 | 0.881 | 0.799 | 1.43 | 32 (32) + 1,184 |
| own 2^18, N 256 | 23,147 | 0.960 | 0.936 | 0.839 | 1.54 | 249 (164) + 1,240 |
| own 2^20, N 1,024 | 31,537 | 0.990 | 0.959 | 0.855 | 1.88 | 1,024 (667) + 1,299 |
| Lance ours, nprobes 128 | 78,184 | 0.976 | 0.900 | | 4.47 | 128 + 200 |
| own 2^15, N 128 | 79,180 | 0.964 | 0.932 | 0.836 | 3.83 | 127 (127) + 1,316 |
| Lance default, nprobes 16 | 131,213 | 0.925 | 0.896 | | 7.30 | 16 + 200 |
| own 2^15, N 256 | 156,237 | 0.981 | 0.943 | 0.844 | 6.99 | 255 (253) + 1,346 |
| Lance default, nprobes 32 | 259,770 | 0.961 | 0.921 | | 14.2 | 32 + 200 |
| Lance default, nprobes 128 | 1,030,817 | 0.991 | 0.935 | | 55.3 | 128 + 200 |

Full tables, every N and the typed queries: `s4/equal-dev.md`, `s4/equal-typed.md`.

- **At equal works scanned, finer cells find more.** The 2^20 cells hold 96.8% of the true top 10 after scanning 8.7K works. Lance's default needs 30 times as many works for the same partition recall (0.961 at 260K), because its 2,230 partitions are 8,200 works each.
- **Best recall per byte: 2^20.** About 0.95 at under 1 MB with an exact rerank.
- **Best recall per request: 2^15.** 127 node requests reach 0.964 partition recall where 2^20 needs 178 contiguous runs (256 nodes) for 0.968. 2^18 sits between and is dominated by one or the other.
- **The right level at 125M is coarser in name.** Each level's cells will hold 6.85 times more works (2^20: about 119 works, the size of today's 2^18 cells; 2^15: about 3,800). So the cell size that is right here (about 34 to 600 works) is reached one or two levels finer at 125M (2^22 to 2^23), or the same levels open fewer cells.

## Why own-search recall can be low: two separate losses

| Setting | partition recall@10 (exact scoring of all opened) | PQ32 then exact rerank R = 100 / 400 / 1,600 | int4 rerank at R = 1,600 |
| --- | ---: | --- | ---: |
| 2^20, N 64 | 0.911 | 0.773 / 0.887 / 0.908 | 0.823 |
| 2^20, N 256 | 0.968 | 0.756 / 0.902 / 0.953 | 0.851 |
| 2^15, N 128 | 0.964 | 0.725 / 0.867 / 0.932 | 0.836 |
| typed, 2^20, N 256 | 0.887 | – / 0.717 / 0.867 | 0.736 |

1. **Cells not opened** (partition recall). Fixed by opening more cells or using finer cells. Small beyond N = 256 at 2^20.
2. **In the opened cells but lost by the compressed codes.** PQ32 on 768 dimensions (24 dimensions per code) ranks poorly. With a shallow rerank (R = 100) it loses 20 points; with R = 1,600 about 1.5 to 3. For typed queries the codebook, fitted on documents, ranks query vectors worse, and recall falls as more works are opened.
3. **The rerank vectors themselves.** int4 costs another 8 to 13 points (cosine 0.983). int8 (cosine 0.99995) would recover them at twice the bytes.

**So the better static design skips the codes:**
- open the cells and fetch their int8 vectors whole (772 B per work, contiguous ranges);
- score exactly;
- recall equals partition recall.

At 2^20, N = 256 that is 8.7K works, 6.7 MB, 178 range requests and recall about 0.968, against 0.94 MB but about 1,300 requests for the PQ-plus-rerank design. This is derived from the partition-recall column, not run end to end.

## Request counts and latency (warm, quiet machine, 300 queries, three repeats)

Client: Python. The lookup is held in memory once per client: 49 MB at 2^15, 389 MB at 2^18, 1.55 GB at 2^20.

| Setting, int4 rerank R = 1,600 | where | p50 / p95 | lookup / codes / rerank (ms) | requests | KiB fetched | recall@10 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 2^15, N 128 | local files | **12.0 / 14.8 ms** | 2.5 / 7.1 / 2.4 | 1,425 | 3,925 | 0.835 |
| 2^18, N 256 | local files | 22.2 / 23.4 ms | 17.0 / 2.5 / 2.6 | 1,389 | 1,570 | 0.836 |
| 2^20, N 256 | local files | 68.3 / 69.9 ms | 65.5 / 1.2 / 1.6 | 1,266 | 962 | 0.848 |
| 2^20, N 256 | HTTP, one keep-alive connection | 148 / 162 ms | 65 / 13 / 70 | 1,266 | 962 | 0.848 |
| 2^15, N 128 | HTTP, six connections | 121 / 142 ms | 2 / 18 / 97 | 1,425 | 3,925 | 0.835 |
| 2^18, N 256 | HTTP, six connections | 127 / 148 ms | 17 / 16 / 94 | 1,389 | 1,570 | 0.836 |
| 2^20, N 256 | HTTP, six connections | 162 / 186 ms | 64 / 16 / 82 | 1,266 | 962 | 0.848 |
| 2^20, N 256, typed | HTTP, six connections | 155 / 177 ms | 64 / 17 / 76 | 1,165 | 921 | 0.734 |
| 2^15, N 128 | HTTP, six connections, **stock LAN server :8800** (20 queries) | **9,888 / 10,915 ms** | 2 / 872 / 9,028 | 1,386 | | |

- **HTTP here is through the machine's LAN address to itself (loopback), not over wifi.**
  - The server is the LAN server's own range handler, with Nagle's algorithm disabled (`rangeserve.py`, port 8814). The stock LAN server (`:8800`) stalls about 41 ms per keep-alive range request: its split header and body writes meet the client's delayed ACK. A browser would hit the same stall. Single-request time on the no-Nagle copy: 0.06 ms.
  - With wifi round trips of about 2 to 5 ms and six parallel connections, 1,300 requests per query would add about 0.4 to 1 s. Over the internet (30 ms) it would add about 7 s.
  - **So the rerank-by-row design is not viable for a browser.** The cell-scan design (127 to 178 contiguous requests) would add about 40 to 150 ms on wifi and about 1 s over the internet, at 6 to 7 MB per query.
  - A Python six-thread client is slower than one connection here because of thread overhead on 0.06 ms requests. A browser's parallel fetches would not pay it.
- **The 2^20 lookup is the slowest stage and too big for a browser** (1.55 GB, 65 ms to score). A browser lookup should be the 2^15 file (49 MB, 2.5 ms) or a two-step lookup (2^15, then the 2^20 children of the best 2^15 nodes).
- Filtering by label is done after fetching. The labels are in the blocks, so it costs nothing extra to read. But to return 100 filtered results the client must open enough cells to contain 100 matches: at 2^20, N = 16, only 87% (field), 43% (subfield) and 22% (year range) of filtered queries got a full 100 (`sweep-d50-2p20-partial.log`, first version). Selective filters need many more cells, and so more requests and bytes, in proportion to 1 / selectivity.

## Things measured in the first version and dropped

The first version used only the 2^20 level with Q19's d50 lookup (PQ32 over the centroids, then a rerank of the best 50 from float16 centroids), with N = 4 to 16. Its recall@10 was 0.56 (N = 4) to 0.68 (N = 16) at 600 to 900 works scanned. Those points sit on the same curve as the tree simulation at equal works; they were low because they scanned 1% of what Lance scanned, as the coordinator pointed out.
