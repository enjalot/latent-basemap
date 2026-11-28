# D1: three fitters for the same centroid layer (OpenAlex)

**Question.** Does global spherical e-means give centroids as good as C1's per-tile Lloyd, at less cost than global Lloyd?

**Setup.** All arms fit on C1's 2M training rows (unit vectors, 768-d) at 65K and 262K centroids.

| Arm | Fit | Device |
| --- | --- | --- |
| tiles-lloyd | C1's centroids: 15 Lloyd steps inside each of 256 tiles | CPU, 8 threads |
| global-lloyd | `faiss.Kmeans`, spherical, 20 iterations, trained on all 2M rows (no subsampling: 2M < k × 256) | 5090, faiss 1.14.3 sm120 build |
| emeans-2, emeans-5 | `faiss.contrib.e_means.Emeans`, spherical, 2 and 5 epochs, default scaling laws | 5090, faiss 1.16.0; `recipe["assignment_backend"]` = `triton` |

- **Quality** is measured on the 4M unseen `proj_8m` references, using exact nearest centroids.
- **Swap.** C3 did not run, so each global arm's centroids were swapped into C1's tiles. Each centroid gets the tile where most of its training members fall: 79 to 85% of members do. Each centroid starts at the mean coarse position of those members. The layout, pq32 routing and `micro_source10` placement are exactly as in C1, and the cells are scored at 4M on the L0 instrument.
- **Inputs** were checked finite before every fit.

**Quantization and mass.**

| Arm | k | Fit wall | Mean cosine, 4M unseen | Clusters < 1/10 mean mass | Empty | Mass CV | Max mass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiles-lloyd | 65K | 128 s | 0.6424 | 5.2% | 0 | 0.70 | 258 |
| global-lloyd | 65K | 97 s | 0.6427 | 4.0% | 0 | 0.72 | 403 |
| emeans-2 | 65K | 4.3 s | 0.6449 | 1.8% | 4 | 0.68 | 222 |
| emeans-5 | 65K | 6.8 s | 0.6473 | 0.3% | 0 | 0.63 | 259 |
| tiles-lloyd | 262K | 65 s | 0.6473 | 0 | 0 | 0.95 | 154 |
| global-lloyd | 262K | 337 s | 0.6469 | 0 | 0 | 0.94 | 163 |
| emeans-2 | 262K | 10.3 s | 0.6508 | 0.1% | 322 | 0.88 | 142 |
| emeans-5 | 262K | 23.4 s | 0.6519 | 0.001% | 3 | 0.84 | 88 |

**Downstream at 4M** (topic retention with 95% interval / top 0.1% / top 1% / B15 / B2000 / R1%):

| Arm | 65K | 262K |
| --- | --- | --- |
| tiles-lloyd (C1) | 72.1 [69.5, 74.6] / 73.0 / 94.0 / 6.62 / 47.4 / 65.4 | 74.96 [72.5, 77.6] / 75.1 / 94.4 / 8.42 / 47.7 / 65.3 |
| global-lloyd | 71.0 [68.5, 73.6] / 73.1 / 94.0 / 6.62 / 46.6 / 63.0 | 74.8 [72.3, 77.3] / 74.9 / 94.2 / 8.59 / 46.5 / 63.1 |
| emeans-2 | 71.4 [68.9, 73.9] / 74.0 / 94.7 / 6.84 / 47.2 / 63.3 | 75.4 [72.9, 77.9] / 76.2 / 95.0 / 8.64 / 47.5 / 64.1 |
| emeans-5 | 72.4 [69.7, 74.9] / 74.7 / 94.8 / 7.37 / 47.9 / 63.9 | **75.6** [73.1, 78.0] / **77.2** / 95.2 / **9.24** / 48.0 / 64.4 |

**Verdict: pass.** Both e-means arms are within 1 point of tiles-lloyd on topic retention at both sizes (−0.7 to +0.6). They match or beat it on top-0.1% share (+0.9 to +2.1). Their wall times of 4 to 23 s are 14 to 33 times faster than global Lloyd. The 1-point bar is the seed spread, so emeans-5 at 262K is better on top 0.1% (+2.1) and B15 (+0.8, about four times the layout seed spread). On topic retention it is level.

**What changed our understanding.**
- **The even masses do not hurt the layer; they help a little.** e-means has the best quantization (mean cosine +0.005 at 262K) and the evenest masses, and it gives the best downstream cell on every measure except R1%. The plan's concern that revival-by-splitting might hurt did not show up.
- **Tiles are not what makes C1's centroids good.** Global centroids swapped into the same tiles score the same or better. Fitting inside tiles mainly costs uneven masses: 5% of clusters under a tenth of the mean at 65K.
- **R1% is 1 to 2 points lower for the global arms.** About 15 to 21% of each global centroid's members sit outside its assigned tile, so routing by tile owner is a little less faithful. This is the only measure where tiles-lloyd leads.
- **On the 5090, e-means picks Triton.** The README does not list RTX 50, but the backend works. Global Lloyd is an order of magnitude slower on the same GPU.

**Cost.** About 0.35 GPU-hours of GPU work for fits, quality and searches, or 0.9 hours of lease time, since layout and placement ran under the lease. Layout and placement took about 2 CPU-core hours for the six swap cells.

**Assets.**
- Fits and quality: `gsv:/data2/latent-basemap-research/ruler-20261109/d/d1-*/` (`centroids.npy`, `fit.json`, `quality.json`).
- Swap cells: `gsv:/data2/latent-basemap-research/ruler-20261109/c/d1-*-k*{,-nearest}/`. The emeans-5 262K cell is symlinked to `gsv:/data/latent-basemap/ruler-20261109-overflow/c/` because of the /data2 floor.
- Scores: `l0/per-query/C_d1-*/4000000.npz`. Code: `experiments/ruler_20261109/d1.py`.
