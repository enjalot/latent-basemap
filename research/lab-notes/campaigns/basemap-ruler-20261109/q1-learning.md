# Q1: the 100M MiniLM centroid file at 2^21

**What was run.**
- D2 had kept its 2^21 e-means centroids (3 epochs on the 100M MiniLM rows: the first 33.3M of fineweb-edu and of RedPajama-V2 and the Pile), but not assignments or masses.
- So this reuses D2's centroids and runs one assignment pass over the same 100M rows, rather than refitting.
- 2^23 was not fitted: F3 did not run, so nothing favors more centroids.

**Pass.**
- Read the raw float32 shards with D2's row index and normalized on the GPU; nearest centroid by inner product.
- TF32 matrix products, as D2's Triton passes; a near-tie may flip.
- 37 GPU-minutes (2,202 s) for 99,996,872 rows. The 3,128 zero rows D2 excluded are marked unassigned.

**The mass distribution.**

| | Value |
| --- | ---: |
| Centroids | 2,097,152 |
| Empty | 369 (0.02%) |
| Rows per centroid, mean / median | 47.7 / 44 |
| 1st / 99th percentile | 7 / 123 |
| Largest | 99,405 |
| Share of centroids under 8 rows | 1.3% |
| Share over 200 rows | 0.03% |
| Gini | 0.30 |
| Mean cosine to the assigned centroid | 0.745 |

**What it means for the build.**
- **References per centroid stay in E1's measured range.** At 100M rows with 2^21 centroids, the median centroid holds 44 rows, and 98% hold 7 to 123. On OpenAlex that range was the flat part of E1's table (74 to 75% topic retention between 15 and 61 references per centroid). In F5 the MiniLM layer's gain grew from 1M to 4M references.
- **One centroid is an outlier.** It holds 99,405 rows, 0.1% of the corpus, probably near-duplicate boilerplate chunks. A point placed against it is fine. A container or leaf built from centroids (F4, Q9) should split it.
- **The file.**
  - pq32 codes for 2^21 centroids are 67 MB, plus 50 MB of float64 positions.
  - With d50, a client fetches 50 × 768 bytes of float16 MiniLM vectors per query: 38 KB.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/q1/`:
  - `assign.u32.npy` (100M; 2^32−1 marks a zero row);
  - `cos.f16.npy`;
  - `mass.npy`;
  - `q1.json`.
- Centroids: `gsv:/data/latent-basemap/ruler-20261109-overflow/d/d2-k2097152/centroids.npy`.
- Code: `experiments/ruler_20261109/q1.py`.
