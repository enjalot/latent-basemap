# Q5: F5's MiniLM layer at 8M references, with 262K and 1M centroids

**Setup.**
- **References.** The benchmark `minilm-mix` `proj_8m` role. Its first 4M are F5's `proj_4m`; the nesting is checked, and every row is clean against the protected, prior held-out and invalid registries and disjoint from training and dev rows.
- **16M references are not available.** `proj_8m` is the largest projection role, and more would need a new role allocation.
- **Truth.** Exact context at 8M (`build_context`, CPU).
- **Network.** F5's (MiniLM 2M, width 2048, 3D), applied to the 4M new references.
- **Centroids.**
  - F5's 262,144 e-means centroids.
  - A new fit of 2^20 (1,048,576) on the same 2M training rows: 5 epochs, 46 s, 1,028,133 live. That is about 2 training rows per centroid.
- **Lookup.** Exact 15 nearest centroids for references; queries by exact lookup or d50.

**Result.** Each cell gives top 0.1% / B15 / R1%.

| Map | 4M references | 8M references |
| --- | --- | --- |
| Network | 35.7 / 1.4 / 74.1 | 35.6 / 0.9 / 75.1 |
| 262K, exact | 77.7 / 10.2 / 70.8 | **82.4 / 8.3 / 72.2** |
| 262K, d50 | 77.7 / 10.1 / 70.9 | **82.5 / 8.2 / 72.3** |
| 1M, exact | 68.2 / 9.4 / 69.8 | 75.0 / 8.2 / 71.1 |
| 1M, d50 | 68.5 / 9.3 / 69.8 | 75.3 / 8.1 / 71.1 |

B2000 at 8M is 33.4 for the network, 39.9 / 39.7 at 262K and 37.6 / 37.5 at 1M. R0.1% is 52.4 for the network, 53.4 / 53.2 at 262K and 51.7 / 51.7 at 1M.

Paired, 1M against 262K with exact lookup:

| | Top 0.1% | B15 | R1% |
| --- | --- | --- | --- |
| 4M | −9.5 [−10.4, −8.7] | −0.8 [−1.2, −0.4] | −1.0 [−1.7, −0.4] |
| 8M | −7.4 [−8.2, −6.6] | −0.1 [−0.4, +0.3] | −1.0 [−1.7, −0.4] |

**What it shows.**
- **The layer keeps gaining as references grow on the space the build will use.** At 262K centroids, top 0.1% goes 58 → 70 → 78 → 82 from 1M to 8M (4 to 31 references per centroid), while the network stays at 35 to 36. R1% rises with it (66.8 → 72.2). This is the same direction as Q4 on MONET at 69.7M.
- **1M centroids fitted on 2M rows are worse at every size.** They are 9.5 points down at 4M and 7.4 at 8M, with no gain in B15 or R1%. Two training rows per centroid is too few. This is the same failure as E1's 1M row on OpenAlex, now on MiniLM. It narrows with more references but does not close by 8M.
- **d50 equals exact everywhere** (within 0.3 points), so F1's client lookup carries to 1M centroids and 8M references.
- **For the 100M build:**
  - With 2^21 centroids fitted on all 100M rows (Q1: 48 rows per centroid), the centroid count is not undertrained.
  - This table cannot say whether 2^21 beats 2^18 at 100M, because both arms here were fitted on 2M rows. That is the question F3 would have answered.
  - It does say that more references per centroid help, so 2^18 at 100M (381 per centroid) is not ruled out by a decline. Q4 on MONET found the layer still improving at 266 per centroid.

**Cost.**
- GPU: about 8 minutes (the 1M fit, and 8M-reference searches at 262K (66 s) and 1M (363 s)).
- CPU: about 3 core-hours (gather, 8M context, placements, scores).
- Storage: 6.6 GB (6.1 GB of reference vectors).

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/f5/q5/`: `data.json`, `ref8m-tail.f32.npy`, `context/`, `emeans-k1048576/`, `cell-k*-{exact,d50}/`, `per-query/`.
- The 262K searches at 8M are in `f/f5/emeans-k262144/top15-exact-reference-8m.npy`.
- Code: `experiments/ruler_20261109/q5.py`.
