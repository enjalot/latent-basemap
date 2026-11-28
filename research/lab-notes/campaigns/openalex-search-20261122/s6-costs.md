# S6: what hosting 125M would cost

Every size below is measured at 18,273,675 works and multiplied by **125,130,657 / 18,273,675 = 6.848**. Query latency and recall were not measured at 125M and may not scale linearly (last section). Prices:
- **Cloudflare R2** (developers.cloudflare.com/r2/pricing, page dated 2026-10-30, read 2026-11-22): $0.015 per GB-month, Class B (read) operations $0.36 per million, Class A $4.50 per million, egress free. Free tier: 10 GB-month, 1M Class A and 10M Class B per month.
- **Server prices and electricity are assumptions** (marked), not quotes.

## Sizes

| Item | 18.27M (measured) | 125M (× 6.848) |
| --- | ---: | ---: |
| Lance table (vectors float16 26.1 GiB of it, titles, labels, doi, map x y z, cluster ids) | 30.4 GB | 208 GB |
| IVF_PQ default index | 0.96 GB | 6.6 GB |
| full-text index on title | 0.57 GB | 3.9 GB |
| scalar indexes (field, subfield, topic, year) | 0.19 GB | 1.3 GB |
| **Lance total** | **32.1 GB** | **220 GB** |
| Own static, cell-scan design: ids + int8 vectors by cell (772 B per work) + labels | 14.2 GB | 97 GB |
| Own static, codes design: blocks (43 B) + int4 rerank vectors (384 B) | 7.8 GB | 53.5 GB |
| Lookup (2^15 centroids float16 + offsets) | 49 MB | 49 MB at the same level; 389 MB at 2^18 |
| Map point sample for the viewer (2M works) | 50 MB | 50 MB |
| Encoder weights (DenseOn) | 0.57 GB | 0.57 GB |

Build cost at 125M, scaled:
- Lance table write: about 10 min.
- Default index: about 17 min at 12 cores, 3.2 core-hours. Note that Lance caps the default at 4,096 partitions, so its partitions would hold about 30,500 works each.
- An index with our centroids: GPU assignment about 7 min plus about 13 min of Lance build. Lance's own exact assignment would take at least 7.5 hours at 12 cores and is not an option.
- Own static files: about 35 min at 8 to 12 cores.

## Three ways to host

| | 1. This machine behind a tunnel | 2. Lance table on R2 + one small server | 3. Static files on R2, our centroid search, by example only |
| --- | --- | --- | --- |
| Storage | 220 GB on `/data2` (184 GiB free now; would need the 18.27M copy removed or `/data`) | R2: 220 GB, $3.15 per month. Server disk: the indexes, about 12 GB, kept local so a query does not fetch them from R2 | R2: 97 GB (cell scan), $1.30 per month |
| What must stay running | the service (encoder + Lance, 1 GiB resident, idle near 0% CPU) and a Cloudflare Tunnel | a 2 vCPU / 4 GB server running the same service; vectors read from R2 for the refine step | nothing: the browser reads ranges from R2 |
| Typed queries | yes (encoder 20 to 60 ms on 1 to 4 threads) | yes | **no** (no encoder); search by example from a clicked paper, plus whatever keyword index is shipped separately |
| Reads per query | local disk, 13 to 36 MiB cold, near 0 warm | about 200 R2 reads per query for refine (k = 10, refine 20; an upper bound if Lance does not coalesce) | about 55 to 180 range reads (contiguous cells) and about 7 MB at a cell scan of about 9K works |
| Monthly at 1K queries a day | **about $0 marginal**; about $11 to $16 if the machine were on only for this (assumed 100 to 150 W at $0.15/kWh) | R2 $3.15 + reads 6M (free tier) + server about $8 to $20 (**assumed** 2 vCPU / 4 GB VPS) = **about $11 to $23** | storage $1.30 + reads 1.6 to 5.4M (free tier) = **about $1.30** |
| at 10K queries a day | same | + $18 reads = about $29 to $41 | + reads 16 to 54M: $2 to $16 = **about $3 to $17** |
| at 100K queries a day | same, CPU bound: about 25 typed queries per second per core at 1 thread, so a few cores busy | + $216 reads, and a bigger server | + $55 to $190 reads |
| Main risk | home uplink and availability; the machine is shared | R2 latency on 200 small reads per query (not measured); keeping the IVF index local is essential | 7 MB per search on a phone; a 49 MB to 0.4 GB lookup on first load; no typed search |

The PQ-codes-plus-rerank static design is cheaper to store (53.5 GB, $0.65 per month). But it needs about 1,300 range reads per query: $14 per month per 1K queries a day, and seconds of latency over the internet (S4). It is not recommended.

## Assumptions and what will not scale linearly

- **Server price** ($8 to $20 for 2 vCPU / 4 GB) and **electricity** (100 to 150 W at $0.15/kWh) are assumptions; neither was looked up.
- **R2 reads per Lance query** assume one GET per refined row and per probed partition with the index on R2. With the index on the server's disk, only the refine reads (about 200) go to R2. Lance's object-store reader may coalesce adjacent rows; not measured.
- **At 125M the default index has 4,096 partitions of about 30,500 works**, so a probe scans 3.7 times more works than here; latency at the same nprobes would rise roughly in proportion. Not measured.
- **Own search at 125M:** each cell holds 6.85 times more works. The same recall at the same works scanned needs fewer, larger cells, or a finer level (2^22 to 2^23). The request and byte figures above assume opening about 9K works per query, as here.
- Recall at 125M is not measured. Neighbourhoods get denser, and at a fixed scan budget recall usually falls.
