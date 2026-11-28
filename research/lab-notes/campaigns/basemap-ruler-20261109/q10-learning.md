# Q10: Leiden over centroids at full population

**Why.** F4 found Leiden over centroids to be the best container method a client can run, at 150 to 512 containers. Q3 checked e-means and the tree at full population, but not this method.

**Setup.**
- **Populations.** OpenAlex: Q3's 18,273,679 rows. MONET: Q3's 19,000,000. MiniLM: T1's 84,674,573.
- **Centroids.** One per 500 population rows: 36,547, 38,000 and 169,349.
  - Fitted with e-means (5 epochs, spherical, 22 to 50 s on the GPU) on each space's training rows: F4's 2M for OpenAlex and MONET, T2's 6M for MiniLM.
  - Masses come from the population: 0, 2 and 780 centroids are empty.
- **Leiden.** As in F4: leidenalg CPM on the similarity-weighted 15-NN graph among centroids, with masses as node sizes and F4's balance rule.
  - Resolutions are bisected toward 150, 512 and 2,048 containers.
  - Two seeds per target.
- **Comparison.** Spherical k-means over the same centroids, weighted by mass, two seeds. This is the client-side analogue of e-means containers.
- **Scores.** F4's one-home shares, against the exact truth in each full population.
  - A query's container is the one its nearest centroid belongs to.
  - **True 15 share:** the share of the query's true 15 nearest whose centroid is in that container.
  - **Top 0.1% share:** the same for its true top 0.1% (18K to 85K rows per query).
  - The GPU pass checked its own counts: 346.8M, 74.9M and 77.8M top-0.1% hits, within 0.002% of 4,096 × the tier size (the gap is ties).

## Result

Values are the range over two seeds.

| Space | Method | Containers | True 15 share | Top 0.1% share | Median size | Largest | Gini |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| OpenAlex 18.27M | Leiden | 162 / 163 | **75.4** | **40.1–40.3** | 108K | 259K | 0.24–0.25 |
| | k-means | 150 | 72.1–72.3 | 39.0–39.4 | 121K | 348K | 0.19–0.20 |
| | Leiden | 481 / 482 | **70.8–71.1** | **30.0–30.4** | 36K | 89K | 0.24 |
| | k-means | 512 | 68.3–68.5 | 28.4–28.7 | 34K | 128K | 0.21–0.23 |
| | Leiden | 2,029 / 2,040 | **64.0–64.1** | **17.6** | 8.4K | 26K | 0.27 |
| | k-means | 2,048 | 62.4–62.6 | 16.5–16.6 | 8.2K | 44K | 0.29–0.30 |
| MONET 19M | Leiden | 141 / 145 | **88.3–88.6** | **68.7–69.1** | 120K | 295K | 0.27 |
| | k-means | 150 | 87.0–87.1 | 65.5–66.1 | 118K | 378K | 0.23–0.24 |
| | Leiden | 470 / 474 | **84.8–85.0** | **58.3–58.4** | 36K | 102K | 0.27–0.28 |
| | k-means | 512 | 83.3–83.5 | 55.7–56.1 | 34K | 146K | 0.26–0.28 |
| | Leiden | 2,182 / 2,227 | 77.7–77.9 | 32.2–32.7 | 8.0K | 23K | 0.28–0.29 |
| | k-means | 2,048 | 77.7 | **34.5** | 8.3K | 43K | 0.31 |
| MiniLM 84.7M | Leiden | 155 / 158 | **72.7–72.9** | 36.2 | 503K | 1.25M | 0.28–0.29 |
| | k-means | 150 | 68.0–68.5 | **36.7–37.5** | 528K | 1.45M | 0.19–0.20 |
| | Leiden | 498 / 517 | **67.8–68.1** | 26.3 | 153K | 391K | 0.27 |
| | k-means | 512 | 63.7–64.0 | 26.5–26.6 | 158K | 421K | 0.21–0.22 |
| | Leiden | 1,863 / 1,864 | **61.8–61.9** | **15.7** | 42K | 116K | 0.27 |
| | k-means | 2,048 | 58.2–58.6 | 14.7 | 39K | 155K | 0.25–0.26 |

**What it shows.**
- **Leiden over centroids stays the better container method at full population.**
  - It keeps 1.3 to 4.9 more points of each query's true 15 than k-means over the same centroids on all three spaces at 150 and 512 containers. The lead is largest on MiniLM (4 to 5 points) and smallest on MONET (1.3 to 1.7).
  - On top 0.1% it leads by 1 to 3 points, except on MiniLM at 150 and 512 (level, within 1.3) and MONET at 2,048, where k-means leads by 2.
  - The two seeds agree within half a point everywhere.
  - At about 2,000 containers on MONET the methods are level on the true 15.
- **F4's 4M result carries to 18 to 85M.** On OpenAlex, Leiden at about 150 containers keeps 75.4% of the true 15, against F4's 71.6 at 4M. The full population's finer centroid set (36.5K against 8,192) helps more than the larger containers hurt.
- **Leiden's largest container is smaller.** Its largest is 0.6 to 0.9 times k-means' at every size, because the balance rule splits giants. Its Gini is higher at 150 and 512 (more mid-sized variation) and lower at 2,048.
- **MONET falls into containers far more cleanly than either text space.** At about 150 containers it keeps 88.5% of the true 15 and 69% of the top 0.1%, against 73 to 75% and 36 to 40% for the text spaces. The space has more distinct regions.
- **For hunt-lab.** The client-side recipe scales to these populations:
  - centroids at one per 500 rows;
  - Leiden CPM with masses;
  - F4's balance rule.

  MiniLM at 150 containers gives a median of half a million members per container, which needs Q9's third level and T4's interior.

**Cost.**
- GPU: 14 minutes. That covers three e-means fits, and three population passes for assignment and the per-query, per-centroid top-0.1% counts (561, 129 and 101 s).
- CPU: about 4.5 core-hours, almost all leidenalg, single-threaded.
  - MiniLM's 169K-centroid graph took 2.5 to 13 minutes per resolution: 9 grid points plus about 7 bisection steps, per seed.
  - OpenAlex and MONET took about 15 minutes each.
- Storage: 3.6 GB, mostly the dense count arrays (4,096 × k, int32) and MiniLM's labels.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/q10/{minilm,openalex,monet}/`:
  - `centroids.npy`, `fit.json`;
  - `labels.npy` (each population row's nearest centroid);
  - `stream.npz` (truth centroids, counts, centroid graph, masses), `stream.json`;
  - `leiden-k*-s*.npy` (the partitions);
  - `leiden.json` (every result, k-means included).
- Code: `experiments/ruler_20261109/q10.py`.
