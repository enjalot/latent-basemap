# F1: a lookup a client can afford (OpenAlex)

**Question.** Exact references are free at build time. What does a client need on the query side to keep net3's full-vector quality (86.2% topic retention, E2) without holding the 409 MB vector file?

**Setup.**
- **Layer.** net3: D1's `emeans-5` 262,141 live centroids at their `UC_W2048_D3` positions, 15 nearest centroids, `micro_source10`.
- **References.** The 4M references are placed once with exact vectors (E2's `net3-c` cell). Only the query side changes, except in a100.
- **Instrument.** L0 at 4M with the 4,096 dev queries; intervals are paired over queries.
- **Codes and vectors.** pq64, pq96 and the 8-bit scalar code are fitted, like pq32, on L1's 500K `train_4m` sample. Reranked vectors are float16, as a client would fetch them, 1,536 bytes each.
- **Network seeds not repeated.** R3 saved only one `UC_W2048_D3`; its extra seeds are width 1024.
- **Randomness.** None of these cells has any: lookups and placement are deterministic. Each cell is one run.

**Result.** Gains are paired against cell a (pq32 on both sides).

| Cell | References / queries | Topic retention [95%] | vs a | Top 0.1% | B15 | B2000 | R1% | Client file | Fetched per query |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| a | pq32 / pq32 | 75.8 [73.3, 78.3] | | 75.3 | 9.2 | 46.2 | 71.9 | 15.5 MB | 0 |
| b | exact / exact | 86.2 [83.8, 88.6] | +10.4 [+7.7, +13.0] | 85.2 | 14.1 | 55.4 | 76.8 | 409 MB | 0 |
| c | exact / pq32 | 74.4 [71.9, 77.0] | −1.4 [−3.2, +0.4] | 79.3 | 9.8 | 48.8 | 73.3 | 15.5 MB | 0 |
| d15 | exact / pq32 picks 15, exact weights | 73.9 [71.4, 76.5] | −1.9 [−3.7, +0.1] | 79.3 | 10.0 | 48.9 | 73.4 | 15.5 MB | 23 KB |
| **d50** | exact / pq32 top 50, exact rerank to 15 | **86.5 [84.1, 89.0]** | **+10.7 [+8.1, +13.4]** | 85.2 | 14.0 | 55.2 | **76.7** | **15.5 MB** | **77 KB** |
| d100 | the same, top 100 | 86.3 [83.8, 88.8] | +10.5 | 85.2 | 14.0 | 55.3 | 76.7 | 15.5 MB | 154 KB |
| d200 | the same, top 200 | 86.4 [84.0, 88.9] | +10.6 | 85.2 | 14.1 | 55.4 | 76.8 | 15.5 MB | 307 KB |
| e64 | exact / pq64 | 83.1 [80.7, 85.6] | +7.3 | 84.0 | 12.1 | 52.9 | 75.6 | 23.9 MB | 0 |
| e96 | exact / pq96 | 84.3 [81.8, 86.8] | +8.5 | 84.9 | 13.0 | 54.0 | 75.9 | 32.2 MB | 0 |
| e8 | exact / 8-bit scalar | 86.3 [83.9, 88.8] | +10.5 | 85.2 | 14.1 | 55.3 | 76.8 | 208 MB | 0 |
| a100 | pq32 top 100, exact rerank, both sides | 86.3 [83.8, 88.8] | +10.5 | 84.9 | 13.9 | 55.1 | 76.6 | 15.5 MB | 154 KB |

- **Client file.** Codes for 262,141 centroids, plus three float64 numbers per centroid for position and the codebook, as G5 counted them.
- **Paired against b.** d50 differs by +0.3 [−0.6, +1.3] topic retention and −0.1 [−0.2, +0.1] R1%. e8 differs by +0.2 and 0.0. e96 is −1.9 [−3.8, 0.0] topic retention and −0.9 R1%.

**Verdict: pass. The named lookup is d50.**
- d50 keeps topic retention within 2 points of cell b; it is in fact 0.3 above.
- Its R1% is 76.7, against a bar of 75.
- It fetches 77 KB per query, on top of the 15.5 MB pq32 file.
- d50 is the smallest shortlist tested that passes; d15 fails.
- F2 and F5 use d50.

**What changed our understanding.**
- **The loss is in which centroids are found, not in the weights.**
  - d15 keeps pq32's 15 and weights them with exact vectors. It recovers nothing: 73.9 against c's 74.4.
  - pq32's top 50, reranked exactly, recovers everything.
  - The reranked 15 match the exact 15 in 79% of slots at d50, 89% at d100 and 95% at d200. The cell scores do not move between those three.
  - Getting most of a query's 15 right is enough.
- **Mixed lookups hurt.** Exact references with pq32 queries (c) score 1.4 points below pq32 on both sides (a) for topic retention, though higher on top 0.1% and R1%. When both sides use the same approximate lookup, the errors align. When only the query side is approximate, the query lands among the wrong exact neighbors.
- **Bigger codes help but cost bytes.** pq64 and pq96 close 70% and 82% of the gap at 1.5 and 2.1 times pq32's file. The 8-bit code closes all of it at 13 times. None beats a 77 KB fetch.
- **a100 shows the build can use the same rule as the client.** References get within 0.2 of exact on every measure, so a build without full vectors at placement time would lose almost nothing.

**Cost.**
- 88 s of GPU time for the searches: the query codes and the 4M-reference shortlist of 100.
- About 2 CPU-core hours: each query cell plus its score is about 1 minute on 8 threads, and a100 placed 4M references in 95 s.

**Assets.**
- Cells: `gsv:/data2/latent-basemap-research/ruler-20261109/f/f1-*/`.
- Searches, codecs and the byte table: `f/f1/` (`bytes.json`).
- Scores: `l0/per-query/F_f1-*/4000000.npz`.
- Code: `experiments/ruler_20261109/f1.py`, `f1_cells.sh`.
