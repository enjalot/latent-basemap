# Q13: 8-bit and float16 centroid files at 2^18

**Why.** T1's d50 lookup needs a per-query fetch of 50 float16 centroid vectors (38.4 KB). At 2^18, a file holding every centroid vector at 8 bits or float16 is 100 to 200 MB. Q13 asks whether that file, with no fetch at all, is an option.

**Setup.**
- T1's map at 2^18: exact references, placement unchanged.
- **Queries:** the exact 15 nearest among the decoded centroid vectors, placed with micro_source10 using the decoded vectors.
- **sq8:** faiss 8-bit scalar quantizer, inner product, fitted on the same 500K population rows as T1's pq32.
- **f16:** float16 copies of the centroid vectors.
- **Scoring:** at 8M and the full 84.7M, all 4,096 dev queries.

| Client lookup | File (vectors + float32 positions) | Fetch per query | Exact 15 found | Top 0.1% (8M / 84.7M) | B15 | B2000 | R1% |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| d50 (pq32 + fetch) | 11.9 MB | 38.4 KB | 88.7% | 91.6 / 93.8 | 12.7 / 4.1 | 44.2 / 38.5 | 73.8 / 77.5 |
| sq8 | 103.8 MB | 0 | 99.3% | 91.6 / 93.6 | 12.6 / 4.2 | 44.2 / 38.5 | 73.8 / 77.5 |
| f16 | 204.5 MB | 0 | 99.99% | 91.6 / 93.6 | 12.6 / 4.2 | 44.2 / 38.5 | 73.8 / 77.4 |
| exact float32 (not a client) | | | 100% | 91.6 / 93.6 | 12.6 / 4.2 | 44.2 / 38.5 | 73.8 / 77.4 |

**What it shows.**
- **All four are the same map to 0.2 points.** The d50 shortlist misses 11% of the exact 15 centroids, and the decoded files miss under 1%, yet no score moves. The misses are near-ties, and swapping them does not move a query's placement enough to change its neighbors.
- **So the choice is about delivery, not accuracy.**
  - An 8-bit file of 104 MB (about 100 MB at 2^18, so 0.4 KB per centroid) can be loaded once and needs no server.
  - d50 needs an 11.9 MB file and a range-readable 201 MB vector file, from which it fetches 38.4 KB per query.
  - Where a client places many points, or works offline, the sq8 file is simpler. Where first load matters, d50 is smaller.
- **At 2^21 the same files would be 0.8 GB (sq8) and 1.6 GB (f16).** That is why 2^21 needs d50.

**Cost.**
- CPU: about 1 core-hour. Fitting sq8, 4,096 × 262K inner products, placement, and four scorings at 1.7 to 9.4 minutes on 12 threads.
- No GPU.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/t1/q13.json`
- `gsv:.../g/t1/query-{sq8,f16}-k18.npy`
- `gsv:.../g/t1/per-query/{sq8,f16}-k18/`
- Code: `t1.py q13`.
