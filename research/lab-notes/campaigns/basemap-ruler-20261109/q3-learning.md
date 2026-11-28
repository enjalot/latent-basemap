# Q3: F4's container measures at full population (e-means and the tree)

**Question.** Does F4's 4M ranking of container methods hold when the containers are about five times larger?

**Populations.**
- **OpenAlex: 18,273,679 rows**, the largest set the rules allow: `proj_8m`, the universality clean references and F3's free training rows, with protected and held-out rows removed, read from the verified store. The plan's "24M" includes protected rows, which are never read.
- **MONET: the first 19,000,000 universality clean references**, read once through the byte-verified frozen PCA into float16. Their first 4M are R1's references and were checked against the canonical copy.

**Method.**
- F4's centroids (e-means fitted on 2M training rows) and F4's tree are reused unchanged.
- A row's tree container is its nearest leaf's ancestor. 132,328 OpenAlex rows (0.7%) and 68,457 MONET rows (0.4%) have a nearest leaf with no 4M reference, so they take the nearest node at the level instead.
- Truth is each dev query's exact 15 nearest and exact top 0.1% (18,274 and 19,000 rows) over the whole population, streamed on the GPU in float32.

**Share of the true 15 nearest in the query's container** (one home / two homes), with F4's 4M value in parentheses:

| Method | OpenAlex 150 | 512 | 2,048 | 8,192 |
| --- | --- | --- | --- | --- |
| e-means | 67.1 / 82.4 (63.6) | 62.6 / 77.7 (58.7) | 58.4 / 73.6 (54.2) | 53.3 / 67.5 (48.1) |
| tree | 74.3 / 84.0 (70.1) | 69.6 / 80.2 (64.4) | 63.3 / 74.4 (57.3) | 57.0 / 69.5 (49.8) |

| Method | MONET 150 | 512 | 2,048 | 8,192 |
| --- | --- | --- | --- | --- |
| e-means | 83.6 / 92.7 (81.9) | 82.3 / 92.1 (80.7) | 77.8 / 88.6 (76.0) | 70.3 / 83.8 (66.9) |
| tree | 86.4 / 93.0 (85.2) | 82.7 / 90.8 (80.9) | 76.4 / 85.7 (73.7) | 67.8 / 80.0 (63.7) |

**Share of the true top 0.1%** (one home) is unchanged from 4M to within 0.1 point at every count. OpenAlex e-means: 44.3, 33.5, 19.8, 8.5; tree: 37.4, 26.6, 16.2, 8.1. MONET e-means: 67.4, 61.0, 38.0, 14.1; tree: 63.8, 53.2, 33.3, 14.0.

**Sizes at 150** (median, largest, Gini):

| Method | OpenAlex | MONET |
| --- | --- | --- |
| e-means | 121,266, 210,155, 0.15 | 123,495, 368,845, 0.20 |
| tree | 109,748, 347,062, 0.33 | 115,522, 430,190, 0.33 |

**What it shows.**
- **The 4M ranking holds.**
  - The tree keeps more of the nearest 15 at 150 and 512, and e-means more of the top 0.1% everywhere.
  - Above 2,000 containers, e-means catches up on MONET and passes the tree.
- **Larger containers keep slightly more of the nearest 15:** 3 to 5 points on OpenAlex and 1 to 4 on MONET. Each container covers more of the space, so a query's closest neighbors are more often inside it.
- **The top-0.1% share does not move.** The true top 0.1% grows with the population as the containers do, so its share depends on the container count, not the population.
- **Sizes scale with the population, and so does the tree's unevenness.** Its largest container at 150 is 347K on OpenAlex and 430K on MONET.
- **Leiden was not part of Q3.** F4's result that Leiden over centroids leads e-means at 150 to 512 rests on 4M.

**Cost.** 5 GPU-minutes per dataset. Before that:
- 70 minutes on 4 CPU threads to read the 19M MONET rows through the frozen PCA, about 5 core-hours;
- two failed starts on a 64 GB score block (65,536 rows × 262K leaves), fixed by 4,096-row blocks.

Storage: 29 GB for the MONET 19M float16 copy, which Q4 also read.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/q3/{openalex,monet}/q3.json`.
- `f/q3/monet-ref19m.f16.npy` with `monet-read.json`.
- Code: `experiments/ruler_20261109/q3.py`.
