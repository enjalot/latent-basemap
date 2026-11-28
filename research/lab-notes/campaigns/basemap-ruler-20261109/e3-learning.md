# E3: the net3 centroid layer on MONET

**Question.** Does E1's named design hold on a second space: `UC_W2048_D3` plus an e-means centroid file, with no tiles?

**Setup.**
- **Data.** MONET frozen-PCA DINO (768-d). The 2M `train_A_2000000` training rows were rebuilt into the C2 cache and checked again: every row passes the frozen-PCA digest, and none overlaps the 4M clean references or the dev queries.
- **Fit.** e-means, spherical, 5 epochs, on the 2M training rows at 65,536 and 262,144 centroids, in 7 s and 25 s on the 5090 (Triton).
- **Positions.** Live centroids (2 empty at 262K) are projected through MONET's `UC_W2048_D3`.
- **Lookup.** pq32 uses C2's codebook, fitted on the first 500K training rows only. Each point is placed with `micro_source10` against its 15 nearest centroids over all centroids.
- **Exact arm.** The same centroids and positions, with the lookup on full float32 vectors.
- **Scoring.** The R1 MONET instrument on the 4,096 dev queries at 1M, 2M and 4M clean references. The CLIP second opinion is R1's `monet_clip`. Gains are paired over queries against `UC_W2048_D3` alone.

**Result at 4M references.** Each column gives the value with its paired gain over the network.

| Map | Top 0.1% | CLIP retention | Top 1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `UC_W2048_D3` | 76.6 | 76.5 | 93.8 | 6.5 | 79.8 | 84.7 | 90.9 |
| 262K, pq32 | 87.8 (+11.2 [+10.4, +12.0]) | 82.3 (+5.7 [+5.2, +6.3]) | 98.4 | 10.8 | 65.6 | 73.4 (−11.3) | 86.0 |
| 262K, exact | 93.2 (+16.5 [+15.8, +17.3]) | 87.5 (+11.0 [+10.5, +11.5]) | 98.7 | 18.4 | 75.7 | 81.4 (−3.3) | 89.5 |
| 65K, pq32 | 88.0 (+11.4 [+10.6, +12.2]) | 82.1 (+5.6 [+5.1, +6.1]) | 99.0 | 9.8 | 66.5 | 74.2 (−10.5) | 86.5 |
| 65K, exact | 95.5 (+18.9 [+18.1, +19.7]) | 86.6 (+10.1 [+9.6, +10.6]) | 99.8 | 15.3 | 76.1 | 81.7 (−3.0) | 89.9 |

**By reference count** (top 0.1% / CLIP retention / B15 / R0.1%):

| Map | 1M | 2M | 4M |
| --- | --- | --- | --- |
| `UC_W2048_D3` | 75.9 / 79.9 / 13.9 / 82.8 | 76.3 / 78.2 / 9.5 / 83.9 | 76.6 / 76.5 / 6.5 / 84.7 |
| 262K, pq32 | 81.0 / 82.2 / 15.8 / 71.1 | 85.0 / 82.4 / 13.4 / 72.1 | 87.8 / 82.3 / 10.8 / 73.4 |
| 262K, exact | 82.7 / 84.9 / 21.5 / 79.1 | 88.5 / 86.5 / 20.8 / 80.4 | 93.2 / 87.5 / 18.4 / 81.4 |

**Verdict: fail, on one condition.**
- **The layer beats the network** on the share inside the true top 0.1% and on CLIP retention at 262K and 4M references, with paired intervals above zero.
- **pq32 keeps 68% of the exact arm's gain on top 0.1%** (11.2 of 16.5), just above the two-thirds bar.
- **It keeps only 52% on CLIP retention** (5.7 of 11.0), below the bar. At 65K the shares are 60% and 56%.
- **The codes cost on MONET as on OpenAlex** (E2 cell c): half the layer's gain is lost to pq32.

**What the layer does to R0.1%.** The network keeps 84.7% of each query's true top-0.1% members among its own top 0.1% on the map. The pq32 layer drops that to 73.4, and the exact layer to 81.4. The layer gathers a query's closest neighbors much more tightly (B15 10.8 to 18.4 against 6.5) at some cost to the broader 0.1% neighborhood. On MONET the cost is small with exact vectors and large with pq32.

**Full population: not run.** The forecast was above the 30 CPU-core-hour gate:
- reading the 69.72M clean references through the byte-verified frozen PCA: C2 read 2M rows in 354 s on 4 threads, so about 14 core-hours;
- pq32 search: about 20 GPU-minutes;
- placement: about 6 core-hours at E3's measured 159 s per 4M on 8 threads;
- full-population scoring with the universality campaign's streaming instrument: bounded there at 11,000 s per map, about 10 to 24 core-hours on 8 threads, plus adapting it to coordinates from outside the campaign.

That totals about 30 to 44 core-hours. Staging the vectors would also take about 107 GB against Part E's 80 GiB ceiling, unless they were streamed.

**Prediction recorded, not scored.** At 69.72M references and 262K centroids there are about 266 references per centroid. E1's no-tile table on OpenAlex falls about 2.4 points of topic retention per doubling past 61 references per centroid (65K centroids: 74.4 at 61, 72.0 at 122). Extrapolating, the layer would keep about 69% of topic accuracy at 266 per centroid, against about 72 at 122 per centroid and 75 to 76 at the 15 to 60 per centroid peak. MONET has no topic labels, so this is a prediction of shape, not of a MONET number. The full-population check is still the test of it.

**Cost.** About 1.4 CPU-core hours (placements, scoring, CLIP) and 0.1 GPU-hours (fits, searches, assignment). The training cache was rebuilt in 3.5 minutes.

**Assets.**
- Fits and searches: `gsv:/data2/latent-basemap-research/ruler-20261109/e/e3-k{65536,262144}/` (`centroids.npy`, `live.npz`, `top15-{pq32,exact}-*.npy`, `fit.json`, `gpu.json`).
- Cells: `e/e3-net3-k*-{pq32,exact}/`. CLIP: `e/e3-clip.csv`.
- Scores: `r1/per-query/monet/E_e3-*/`. Code: `experiments/ruler_20261109/e3.py`, `e3_gpu.sh`, `e3_cells.sh`.
