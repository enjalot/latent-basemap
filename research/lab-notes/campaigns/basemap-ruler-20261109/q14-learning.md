# Q14: EVoC cores over the 100M map's 2^18 centroids

**Why.** Q8 found that EVoC cores over 8,192 centroids are stable across seeds, which makes them candidates to carry names. Q14 repeats this at corpus size.

**Setup.**
- **Centroids:** T1's 2^18 centroids, with population masses (median 312).
- **EVoC input:** each centroid repeated round(mass / median mass) times, clipped to 1 to 8, with 1e-3 jitter. That gives 508,000 points. A centroid's label is the majority over its copies.
- **Runs:** EVoC 0.3.2 with three seeds, 43 to 53 s each.
- **Truth:** each dev query's true 15 nearest in the 84.7M population. A query's container is that of its own nearest centroid; noise goes to the nearest core.

| Layer | Clusters (3 seeds) | Noise (share of population mass) | Core ARI (centroids core in both seeds) | ARI, all centroids | True 15 kept, noise to nearest core | Queries on core centroids |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 0 | 8,160 / 8,168 / 8,114 | 64% | 0.87–0.88 | 0.38–0.39 | 54.0 | 36% |
| 1 | 1,507 / 2,265 / 3,104 | 63% | 0.84–0.88 | 0.40–0.46 | 63.4 | 40% |
| 2 | 537 / 355 / 502 | 64–65% | 0.84–0.88 | 0.47–0.51 | 66.9 | 38% |
| 3 | 91 / 104 / 169 | 64–66% | 0.82–0.89 | 0.45–0.52 | 74.4 | 40% |
| 4 | 14 / 35 / 72 | 62–63% | 0.62–0.83 | 0.41–0.52 | 78.8 | 35% |

**What it shows.**
- **Cores stay stable at corpus size.** Centroids that two seeds both call core agree at ARI 0.82 to 0.89 from 100 to 8,000 clusters. That matches Q8 at 4M (0.83 to 0.90) and is far above the 0.38 to 0.52 for all centroids.
- **But noise doubles.**
  - Two thirds of the population's mass (62 to 66%) is noise at every layer, against 35 to 48% at 4M with 8,192 centroids.
  - Only 35 to 40% of queries sit on a core centroid.
  - At 2^18 centroids each centroid is a small, specific region, and EVoC finds dense cores in only a third of them.
- **Cluster counts per layer are not stable.** A layer has 1.5K to 3.1K clusters at layer 1 and 91 to 169 at layer 3, depending on the seed. A naming layer must be chosen by its count, not its index.
- **For names.**
  - Cores over 2^18 centroids can carry names for the third of the map that is clearly something.
  - At 8,192 centroids, Q8's cores covered more than half.
  - A coarser centroid set, such as F4's 8,192 fitted over the 100M population, may be the better base for names. That was not run.

**Cost.** CPU about 0.5 core-hours (EVoC 2.5 minutes in all, plus the measures). No GPU.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/t1/q14.json`
- Code: `t1.py q14` (env/cugraph for EVoC).
