# H1: evening out the map

**Why.** The 84.7M MiniLM map is clumpy. 69% of rows sit in leaves over 300 at 2^21 (Q7's leaf rule), and T3's placement settings did not change that. H1 asks whether new positions for the same centroids can even the map out without losing scores. The client file and the client code stay the same: a point is still placed by `micro_source10` against its 15 nearest centroids, re-placed from saved neighbor ids.

**Setup.**
- **Development:** 4M references on T3's three cells (MiniLM, OpenAlex, MONET; 262K centroids; exact references, d50 queries). Scores are paired against base (network positions) over queries.
- **Arms:**
  - **refine-E-mdM:** umap-learn 0.5.12, 3D, centroids only. It starts at the network positions and uses the exact 16-NN graph among centroids (self first, cosine). E = 20, 50, 200 epochs; min_dist 0.1 and 0.5; three seeds (42, 43, 44) at 200 epochs.
  - **mass:** each centroid repeated round(mass / median mass) times, capped at 1 to 8, with 1e-3 jitter. The copies are refined for 200 epochs and each centroid takes the mean position of its copies.
  - **eq-D:** a k-d transform of the base positions. Mass-weighted centroids are split at the mass median along the widest axis, to depth D, and each cell is mapped linearly onto an equal-volume box.
  - **Combinations:** refine-200-md0.1 then eq-12 or eq-15, and blends a quarter and a half of the way from base to refine-200-md0.5, after a similarity transform.
- **Occupancy:** Q7's rule, the smallest uniform grid whose mean occupied leaf is ≤ 74 (gmax 512 at 4M; T1's bisection at 84.7M on a 20M-row sample). Reported as the share of rows in leaves over 300. Containers: 150 mass-weighted spherical k-means clusters over the centroids (seed 20261114); 20 are picked across sizes and measured on their own.
- **Pass line (plan):** under 20% in leaves over 300 on all three spaces, with top 0.1%, B15 and R1% each within 1 point of base or better.
- Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/h1.py` and `h1full.py`. Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/h/h1/` (`report.json`, `seed-agreement.json`, `full/`, `full/q17.json`).

## Development at 4M: arm table

Each cell: share in leaves over 300, then the change against base in top 0.1% / B15 / R1% / R0.1% / B2000, in points. Base occupancy is 60.5% (MiniLM), 59.2% (OpenAlex) and 59.8% (MONET). Seed 42 is shown. The three seeds of refine-200 differ by at most 0.2 points on any score and 0.5 points of occupancy.

| Arm | MiniLM | OpenAlex | MONET |
| --- | --- | --- | --- |
| refine-20-md0.1 | 32.7% / +0.0 / +0.1 / −0.9 / −4.2 / −3.6 | 28.9% / +0.1 / +0.3 / −0.2 / −5.1 / −5.1 | 45.0% / −0.8 / −0.0 / +1.4 / −5.5 / −7.2 |
| refine-50-md0.1 | 34.6% / +0.5 / +0.2 / −0.0 / −1.3 / −0.5 | 32.3% / +0.8 / +0.5 / +0.2 / −2.4 / −1.8 | 46.8% / −0.2 / +0.2 / +1.5 / −3.2 / −4.1 |
| refine-200-md0.1 | 35.9% / +0.9 / +0.2 / +0.7 / +0.1 / +1.2 | 34.8% / +1.4 / +0.5 / +0.7 / −1.1 / −0.0 | 46.7% / +0.1 / +0.5 / +1.6 / −1.7 / −2.2 |
| refine-20-md0.5 | 12.0% / −0.7 / +0.4 / −1.3 / −6.7 / −6.7 | 9.4% / −0.6 / +0.5 / −0.1 / −7.5 / −8.2 | 21.5% / −1.9 / +0.5 / +1.7 / −5.7 / −7.5 |
| refine-50-md0.5 | 11.5% / −0.5 / +0.4 / −0.6 / −5.4 / −5.2 | 10.4% / −0.4 / +0.5 / +0.6 / −5.8 / −6.2 | 22.5% / −1.7 / +0.7 / +2.1 / −4.3 / −5.6 |
| **refine-200-md0.5** | **11.6% / −0.3 / +0.4 / −0.3** / −4.8 / −4.3 | **10.0% / −0.4 / +0.5 / +0.7** / −5.3 / −5.6 | 22.5% / −1.5 / +0.7 / +2.3 / −3.6 / −4.6 |
| mass | 26.4% / +2.1 / +0.1 / −2.2 / −0.3 / +1.8 | 26.9% / +2.6 / +0.4 / −1.5 / −1.2 / +0.7 | 39.2% / +1.0 / +0.4 / +1.2 / −1.7 / −1.6 |
| eq-6 | 61.3% / −0.3 / −0.1 / −3.6 / −2.3 / −1.9 | 58.1% / −0.1 / −0.2 / −2.8 / −2.5 / −2.7 | 62.2% / −0.3 / −0.3 / −1.3 / −2.3 / −2.5 |
| eq-9 | 52.1% / −0.3 / −0.2 / −6.0 / −4.4 / −3.5 | 55.5% / −0.1 / −0.1 / −4.5 / −3.9 / −3.6 | 61.2% / −0.4 / −0.5 / −2.7 / −5.1 / −4.7 |
| eq-12 | 34.4% / −0.3 / −0.1 / −8.0 / −7.8 / −6.2 | 38.2% / −0.3 / −0.1 / −6.2 / −7.6 / −6.4 | 49.2% / −0.7 / −0.5 / −3.5 / −8.6 / −8.4 |
| eq-15 | 7.2% / −0.3 / −0.1 / −9.7 / −11.3 / −9.6 | 10.7% / −0.3 / −0.1 / −7.6 / −10.9 / −10.1 | 17.3% / −0.7 / −0.4 / −4.8 / −13.8 / −14.3 |
| refine-200-md0.1 + eq-12 | 25.3% / +0.2 / +0.0 / −7.8 / −6.7 / −4.4 | 26.8% / +0.6 / +0.2 / −5.1 / −7.1 / −5.6 | 37.9% / −0.4 / −0.2 / −2.5 / −10.3 / −10.4 |
| refine-200-md0.1 + eq-15 | 7.3% / +0.1 / +0.0 / −9.2 / −9.1 / −7.2 | 7.8% / +0.5 / +0.2 / −6.0 / −9.3 / −7.9 | 13.1% / −0.6 / −0.3 / −3.6 / −14.2 / −14.9 |
| blend 0.25 → refine-200-md0.5 | 43.7% / +0.2 / +0.3 / +0.1 / −0.5 / −0.1 | 42.9% / +0.3 / +0.3 / +0.4 / −0.5 / −0.3 | 48.1% / −0.5 / +0.5 / +0.5 / −0.8 / −0.8 |
| blend 0.5 → refine-200-md0.5 | 30.4% / −0.0 / +0.3 / −0.2 / −1.9 / −1.4 | 29.9% / +0.2 / +0.5 / +0.6 / −2.3 / −2.0 | 40.4% / −0.7 / +0.6 / +0.9 / −2.0 / −2.2 |

Other measures for the main arms:

| Arm | Containers in leaves > 300 (MiniLM / OpenAlex / MONET) | Axis agreement with base (Spearman, 3 axes, MiniLM) | Median query displacement, base radii (MiniLM / OpenAlex / MONET) | OpenAlex topic retention |
| --- | --- | --- | --- | ---: |
| base | 57.8 / 62.9 / 64.6% | 1 | 0 | 86.5 |
| refine-200-md0.5 | 40.0 / 36.9 / 45.9% | .87 / .93 / .89 | 250 / 270 / 1,042 | 85.6 (−0.4) |
| refine-200-md0.1 | 49.2 / 47.6 / 55.1% | .90 / .94 / .89 | 234 / 251 / 862 | 86.5 (0.0) |
| mass | 43.1 / 39.6 / 48.6% | .91 / .94 / .92 | 213 / 256 / 832 | 86.5 (0.0) |
| eq-15 | 40.1 / 30.0 / 34.1% | .96 / .94 / .82 | 315 / 389 / 1,333 | 86.0 (−0.2) |
| blend 0.25 | 54.1 / 54.5 / 59.1% | .99 / 1.00 / .99 | 62 / 77 / 268 | 86.5 (0.0) |

Seeds of refine-200 agree with each other at Spearman .996 to .999 per axis on all three spaces, after a similarity transform (`seed-agreement.json`).

**No arm passes on all three spaces.** refine-200-md0.5 passes on MiniLM and OpenAlex. On MONET it fails on occupancy (22.5% against the 20% line) and on top 0.1% (three-seed mean −1.6, against the −1 line). It is the arm closest to the line and the one named for full size.

**The frontier.**
- min_dist sets occupancy. 0.5 gives 10 to 23%; 0.1 gives 29 to 47% whatever the epochs.
- Epochs set the scores. At min_dist 0.5, R0.1% loses 6.7 points at 20 epochs and 4.8 at 200 on MiniLM.
- refine-200-md0.1 is the best scoring arm (all local scores up, R1% +0.7 to +1.6). It halves the oversized-leaf share but does not reach the line.
- Every arm that evens out costs broad scores at the 4M scale: R0.1% falls 3.6 to 5.3 points and B2000 4.3 to 5.6 at refine-200-md0.5. The pass line does not include R0.1% and B2000. This loss is the main cost.
- eq-D evens by construction but costs 5 to 10 points of R1%. The cells cut through real neighborhoods.
- mass raises top 0.1% (+1.0 to +2.6) but reaches only 26 to 39% occupancy.
- Containers stay clumpier than the whole map in every arm (37 to 46% at refine-200-md0.5). Evening out works between regions more than inside them.

## Full size: 84.7M MiniLM (N6 build), refine-200-md0.5, seed 42

The refinement runs on the 2^21 and 2^18 centroids (24 min of CPU at 2^21). Every row is re-placed from T1's saved top-15 ids; the chart is recomputed because the offsets depend on the positions. Scores use T1's instrument with outside queries, paired against the N6 build at network positions. Each cell gives the arm's value, then the change and its 95% interval in brackets.

| Map | References | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | --- | --- | --- | --- | --- |
| 2^21 d50 | 1M | 30.1 (−9.7 [−10.6, −8.7]) | 7.5 (+0.5) | 46.3 (−7.6) | 39.2 (−7.9) | 63.6 (−2.9) |
| | 4M | 40.0 (−8.1 [−9.0, −7.1]) | 8.4 (+0.4) | 41.5 (−5.1) | 48.4 (−5.7) | 70.8 (−1.3) |
| | 8M | 50.8 (−6.7) | 10.0 (+0.2) | 38.4 (−3.5) | 52.4 (−4.5) | 73.8 (−0.2) |
| | 32M | 89.0 (−0.8 [−1.2, −0.4]) | 13.1 (+0.1) | 34.1 (+1.0) | 59.2 (−2.9) | 78.0 (+0.8) |
| | **84.7M** | **97.0 (−0.1 [−0.2, +0.1])** | **10.3 (+0.5 [+0.3, +0.8])** | **32.3 (+1.4 [+0.8, +2.0])** | **62.5 (−2.9 [−3.7, −2.1])** | **80.2 (+0.8 [+0.1, +1.6])** |
| 2^18 d50 | 1M | 46.5 (−5.5) | 12.1 (−0.3) | 48.9 (−6.1) | 42.5 (−6.0) | 64.9 (−2.2) |
| | 4M | 82.2 (−0.9) | 15.0 (−0.1) | 45.5 (−3.9) | 51.4 (−4.6) | 71.5 (−1.2) |
| | 8M | 91.5 (−0.1) | 12.8 (+0.2) | 42.6 (−3.1) | 54.8 (−4.2) | 73.8 (−0.9) |
| | 32M | 93.4 (+0.1) | 7.2 (+0.4) | 38.3 (−1.1) | 59.5 (−3.7) | 76.6 (−0.6) |
| | **84.7M** | **93.8 (+0.2 [−0.2, +0.4])** | **4.4 (+0.3 [+0.1, +0.6])** | **37.7 (−0.3 [−0.7, +0.1])** | **61.6 (−3.4 [−4.1, −2.7])** | **77.7 (−0.6 [−1.2, +0.2])** |

Exact queries give the same numbers within 0.2 points (d50 equals exact at full size).

| Occupancy at 84.7M | Base (N6) | refine-200-md0.5 |
| --- | ---: | ---: |
| 2^21, whole map, in leaves > 300 | 69.5% | **4.4%** |
| 2^21, largest leaf | 37,886 | 5,087 |
| 2^21, inside 20 containers | 82.7% | 74.8% |
| 2^18, whole map | 48.6% | **11.6%** |
| 2^18, largest leaf | — | 3,450 |
| 2^18, inside 20 containers | — | 28.6% |

**At full size the arm passes on MiniLM at both counts.** It meets the occupancy line with room to spare (4.4% and 11.6%). Top 0.1%, B15 and R1% are within 1 point or better. The cost is R0.1%: −2.9 at 2^21 and −3.4 at 2^18, which is outside the pass line's measures.

**The small-tier losses come from the dilution of the placement.** At 1M to 8M references the arm loses 6 to 10 points of top 0.1% at 2^21, where most centroids hold one or no reference. By 32M the loss is under 1 point. The working build is scored at full size, so this does not affect it. A collection of a few million rows placed through the 2^21 file would see it.

**Inside containers the clumps remain at 2^21** (74.8% against 82.7%), though the largest leaf falls from 42K to 7.6K (median over containers). At 2^18 the containers even out (28.6%).

## Pictures (2^21, 2M-row sample, 84.7M build)

Density (log hexbin, three axis-aligned projections):

![base density](h1-density-k21-base.png)
![refine-200-md0.5 density](h1-density-k21-refine-200-md0.5-s42.png)

20 of the 150 containers, colored (axes 0 and 1):

![base containers](h1-containers-k21-base.png)
![refine-200-md0.5 containers](h1-containers-k21-refine-200-md0.5-s42.png)

The base map has filaments, voids and dense knots. The refined map is a near-homogeneous ball with small outlying islands: the voids fill and the filaments thicken into regions. Containers keep their relative placement (brown top left, cyan bottom left, olive right) but spread into overlapping clouds instead of compact shapes. This shows both the gain (no knots) and the cost: boundaries between regions are softer, consistent with the R0.1% loss.

## Q17: seed dependence at full size

The same arm at 2^21 with seeds 42, 43 and 44. Outside queries, 84.7M, exact.

| Seed | Top 0.1% | B15 | B2000 | R0.1% | R1% | In leaves > 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 97.04 | 10.35 | 32.29 | 62.49 | 80.19 | 4.38% |
| 43 | 97.10 | 10.29 | 32.56 | 62.40 | 80.13 | 4.37% |
| 44 | 97.10 | 10.26 | 32.50 | 62.55 | 80.05 | 4.38% |

- The scores span at most 0.27 points across seeds. Axis agreement between seeds is Spearman .9988 to .9991 per axis on placed rows after a similarity transform.
- Agreement with the base map is .92 / .89 / .92.
- **A shipped set of positions does not depend on the seed** in any way the measures can see. The axes move away from the network's (agreement .89 to .92), so a refined map is not drop-in compatible with network-placed coordinates.

## What this means

- Evening out is possible at full size on MiniLM at no cost to local scores, with about 3 points of R0.1% given up. The named arm is refine-200-md0.5.
- At 4M on MONET the same arm misses the line. H2 applies it to the 69.7M MONET build (see `h2-learning.md`).
- The decision for the owner is whether the even map is worth losing 3 points of R0.1% and losing compatibility with network coordinates.
