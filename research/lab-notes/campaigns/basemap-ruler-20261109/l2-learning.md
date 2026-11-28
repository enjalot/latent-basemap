# L2: detail against bytes for the pq32 reference layer

**Question.** How much of the reference layer's detail survives when a request ships fewer fitted references? Does it matter how they are chosen?

**Setup.** pq32, the best passing L1 arm, is used throughout, with 4,096 development queries scored against all 4M `proj_8m` references.
- Each cell keeps 65K, 262K, 1M or 2M fitted points inside the same 512 tiles of the October 4M partition. Tiles keep points in proportion to their size, with a minimum of 32 per tile.
- **Selection.** Points are chosen uniformly, by farthest-point coverage on unit vectors, or as k-means centroids on unit vectors with 15 Lloyd steps per tile. The k-means centroids stand in for the points, and their cluster mass is saved.
- **Layout.** Kept points are laid out cold with the October recipe (`reference_core.cold_layout`, openTSNE 1.0.4, exact top-15 graph among kept points in a tile), then packed into the October floorplan.
- **Placement.** Every reference that is not kept, and every query, is placed like a query. It gets a pq32 lookup of its 15 nearest kept points in its tile, then `micro_source10` against the kept layout.
- **Request bytes.** A pq32 code and float64 coordinates per kept point (48 bytes), the 0.8 MB codebook, and tile owners and bounds.

**Deviation from the plan.** Points that are not kept are placed with `micro_source10`, not the eight-start race. The race needs at least 128 kept points per tile and costs about 0.09 CPU seconds per point. With 2 to 4 million points per cell, that is 50 to 100 CPU-hours per cell. The all-4M cell shows what this deviation costs: B15 is 19.1 with `micro_source10` against 23.4 with the race (L1 pq32). Topic retention is 83.7 against 85.9.

**Curve** ([l2-curve.png](l2-curve.png); numbers in `gsv:/data2/latent-basemap-research/ruler-20261109/l2/curve/l2-curve.csv`). Topic is retention of the embedding's topic vote; the other columns are raw percentages. Intervals on topic retention are about ±2.4 points.

| Cell | Request MB | Topic ret. | Top 0.1% | Top 1% | B15 | B2000 | R1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform 65K | 4.1 | 69.1 | 61.5 | 87.9 | 4.75 | 49.7 | 72.5 |
| uniform 262K | 13.9 | 75.3 | 70.2 | 91.8 | 7.48 | 52.5 | 72.8 |
| uniform 1M | 50.8 | 79.7 | 76.2 | 94.2 | 11.07 | 55.5 | 72.7 |
| uniform 2M | 100.8 | 80.7 | 78.8 | 95.0 | 13.57 | 57.1 | 72.8 |
| fps 65K | 4.1 | 64.3 | 57.3 | 86.8 | 3.97 | 43.9 | 72.6 |
| fps 262K | 13.9 | 71.1 | 67.3 | 91.5 | 6.28 | 46.0 | 72.7 |
| fps 1M | 50.8 | 76.7 | 75.6 | 94.3 | 9.04 | 50.6 | 72.8 |
| fps 2M | 100.8 | 78.5 | 80.8 | 95.6 | 11.68 | 54.1 | 72.7 |
| kmeans 65K | 4.1 | 81.5 | 78.6 | 95.7 | 8.55 | 57.8 | 72.8 |
| kmeans 262K | 13.9 | 84.2 | 83.6 | 96.9 | 12.72 | 58.1 | 72.8 |
| kmeans 1M | 50.8 | 82.2 | 84.5 | 97.1 | 14.70 | 58.4 | 72.7 |
| kmeans 2M | 100.8 | 83.4 | 85.1 | 97.3 | 15.44 | 59.0 | 72.7 |
| all 4M, October fit, micro_source10 | 200.8 | 83.7 | 86.8 | 97.4 | 19.09 | 59.0 | 72.8 |
| all 4M, eight-start race (L1 pq32) | 200.8 | 85.9 | 90.9 | 98.5 | 23.36 | 60.0 | 72.8 |
| `UC_W2048_D3` network | 50.4 | 62.6 | 46.7 | 75.2 | 2.83 | 55.0 | 79.5 |

**Three layout seeds, uniform 2M.** The first seed cells (`uniform-2000000-s1042`, `-s2042`) came out bitwise identical to seed 42. October's cold layout starts from scaled initial coordinates, and Barnes-Hut t-SNE uses no randomness, so `random_state` has no effect. Those two cells are void, and their duplicate outputs are kept for the record.

The rerun (`uniform-2000000-j{42,1042,2042}`) adds seeded Gaussian noise at 10% of the initial scale to the initialization, with the same kept points. The layouts differ: the median kept-point displacement from the unseeded layout is 0.17 to 0.18 world units. The spread across the three seeds is:

| Measure | Range |
| --- | --- |
| Topic retention | 80.5–81.6 |
| Inside true top 0.1% | 78.9–79.1 |
| Inside true top 1% | 95.04–95.10 |
| B15 | 13.54–13.71 |
| B2000 | 57.16–57.30 |
| R1% | 72.79–72.83 |

The unseeded cell (80.7 topic retention, 13.57 B15) is inside that range. Layout seed noise is about 0.2 points of B15 and 1 point of topic retention. Both are smaller than every step between budgets in the curve except k-means from 262K to 2M on topic retention.

**Reference points.**
- The global network `UC_W2048_D3` is 50.4 MB as measured; the plan's 14 MB figure does not match the saved model.
- The 548 MB student (`P64_U8_L16`) and the 8.6 MB student (`P1_U1_L16`) were scored only on R1's instrument (universality roles, 4M). There they keep 24.3% and 16.2% topic retention, with B15 of 0.35 and 0.18, against 60.8% for `UC_W2048_D3` on that instrument. So they sit well below the network and every L2 cell. They appear in the figure only as the dotted 548 MB line.
- W4 has no point: the width-4096 fit was stopped by its 6-hour forecast (see `w4-learning.md`).

**What changed our understanding.**
- **Centroids beat samples by a wide margin at small budgets.** At 4.1 MB, k-means keeps 81.5% topic retention against 69.1% for uniform. At 13.9 MB, near the size of a small global network, k-means keeps 84.2% topic retention and 83.6% top-0.1% share. That is within about 2 points of retention of the full 200 MB layer, and 22 points above `UC_W2048_D3` at a quarter of its bytes. The label and tolerance measures saturate by 262K centroids.
- **B15 keeps rising with bytes and does not saturate:** 8.6, 12.7, 14.7, 15.4 and 19.1 from 65K to all 4M. Neighbor-exact detail needs fitted points. Label and neighborhood detail does not.
- **Farthest-point coverage is the worst selection** on every measure. It spends points on outliers, which are rarely anyone's neighbors.
- **R1% does not move** (72.5 to 72.8) across every tile cell, and the network is higher (79.5). Whatever R1% measures here is set by the tile partition, not by the reference layer.
- **The race is worth 4.3 points of B15 over `micro_source10`** at 4M (23.4 against 19.1), about the same as the step from 1M to 4M kept centroids.

**Cost.** Layout takes about 0.22 CPU-hours per 262K kept points (corrected November 11; an earlier version said 0.8) and 3.2 to 3.4 CPU-hours per 2M, with 12 processes in parallel. Placement takes 4 to 13 minutes per cell. The 14-cell queue used 27.8 CPU-hours. Outputs are 13 GiB, about 0.9 GiB per cell.

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/l2/<cell>/{kept.npz,kept-world.npy,reference.npy,query.npy,cell.json,tsne-output.npz}` and `l2/curve/`. Scores are in `l0/per-query/L2_<cell>/4000000.npz`. Code: `experiments/ruler_20261109/{l2.py,l2_tsne.py,l2_curve.py}`.
