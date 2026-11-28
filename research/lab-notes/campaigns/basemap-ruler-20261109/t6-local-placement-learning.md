# T6: can a different fast local placer beat micro_source10?

**Why.** `micro_source10` (`ms10`) has placed every point in the November campaign without being challenged. T3 tuned its settings and L2 showed October's slow eight-start race beats it by 4.3 points of B15 on OpenAlex. T6 asks whether any other fast rule over the same 15 anchors does better, or fixes T4's clumping. Plan: `guides/plan-local-placement-benchmark-20261121.md`.

**Answer: keep `micro_source10` frozen.** No arm clears the promotion bar on any space, so Stage 2 was not run.
- **Weighting and ridge changes are noise-level.** They move B15 by −0.34 to +0.17 points and top 0.1% by −0.21 to +0.15. The bar needs +1.5 B15 on 2 of 3 spaces.
- **The geometry and iterative arms are far worse.** Any rule that lets a point travel beyond `ms10`'s small ball loses 12 to 45 points of top 0.1% and 3.6 to 10 points of B15. It also makes the map clumpier.

## Setup

- **Spaces and inputs:** T3's three 4M cells, read in place (`experiments/ruler_20261109/t3.py`, `space(ds)`):
  - OpenAlex: D1 262K at net3 positions, L0 instrument, with topic vote.
  - MONET: E3 262K at e3-net3 positions, R1 instrument.
  - MiniLM: F5 262K at F5-network positions, F5 instrument.
- **Queries:** 4,096 development queries. Nothing sealed was opened.
- **Anchors, identical for every arm:**
  - References use T3's exact top 15 (`I15`). It equals the first 15 columns of `top50-exact-reference.npy` on all 4M rows in all three spaces.
  - Queries use the d50 shortlist reranked against float16 centroids, as T3 did.
- **Arms:** the plan's 12 plus `ms10`. Constants are as written. The choices the plan leaves open were fixed before any 4M score (`arms.py`, `OPEN_CHOICES`):
  - median gap = median distance from `W_0` to the other 14 anchors;
  - the Voronoi cell is taken against the 14 anchor neighbours only (bound 0.90 × nearest bisector, capped at 1.5 × median gap);
  - `ms-aniso` uses 3 × the chart-weighted variance along the chart direction, so an even neighbourhood gives exactly `ms10`;
  - `opt-stress*` uses SMACOF (Guttman) steps for one free point, projected radially into the Voronoi bound after each step;
  - `opt-umap10`: σ by bisection to Σp = log2 15; UMAP a,b for min_dist 0.1; repulsion γ = 0.1·(1−p); gradients clipped at 4; learning rate 0.1 decaying linearly over the 10 steps; distances in units of the median gap.
- **Measures:**
  - T3's scoring and Q7's leaf rule. I added median leaf size and leaf Gini.
  - J1's wider score at 15 / 100 / 400 / 2,000 / 10,000, computed from exact top-0.1% / top-1% membership. On T3's base it agrees with J1's saved `flat18` scores to within 0.002 points.
  - Paired 95% bootstrap against `ms10` over the 4,096 queries, 1,000 resamples.

## Stage 0: reproduction

`ms10`, re-placed with the new code, is **bitwise identical** to T3's saved `base` layer: 4,000,000 / 4,000,000 reference rows and 4,096 / 4,096 queries in every space. Every per-query score array also matches T3's `base.npz` exactly: 27 of 27 arrays for OpenAlex, 15 of 15 for MONET and MiniLM.

| Space | Top 0.1% | B15 | R1% | Plan's T3 figure | Largest difference |
| --- | ---: | ---: | ---: | --- | ---: |
| OpenAlex | 85.19 | 13.99 | 76.69 | 85.2 / 14.0 / 76.7 | 0.01 |
| MONET | 93.39 | 17.51 | 89.56 | 93.4 / 17.5 / 89.6 | 0.04 (rounding) |
| MiniLM | 77.72 | 10.13 | 70.92 | 77.7 / 10.1 / 70.9 | 0.03 (rounding) |

## Stage 1: paired tables

Δ is the arm minus `ms10`, in points, with its paired 95% interval. Leaves > 300 is the share of the 4M references in Q7 leaves over 300. Offline CPU-s is the total for 4M references: shared prep (vector read, 15-anchor Gram, cosines) plus the arm. Latency is single-threaded, one query per call, and includes the Gram.

### OpenAlex

| Arm | B15 | Δ B15 (95% CI) | Top 0.1% | Δ Top 0.1% | Wider 15 / 100 / 400 / 2k / 10k | R1% | Δ R1% | Topic ret. | Δ topic | Leaves > 300 | Offline CPU-s (4M) | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ms10** | 13.99 | – | 85.19 | – | 85.2 / 58.6 / 42.5 / 27.0 / 12.1 | 76.69 | – | 86.5 | – | 59.2% | 1,570 | 0.092 / 0.094 |
| snap1 | 11.54 | -2.45 (-2.66, -2.25) | 83.91 | -1.28 (-1.51, -1.03) | 83.9 / 58.2 / 42.3 / 26.9 / 12.1 | 76.62 | -0.07 (-0.10, -0.04) | 84.6 | -1.9 (-3.5, -0.4) | 43.5% | 1,536 | 0.047 / 0.049 |
| bary-sim | 3.94 | -10.05 (-10.46, -9.62) | 40.33 | -44.86 (-45.90, -43.88) | 40.3 / 36.5 / 31.9 / 23.0 / 11.4 | 78.85 | +2.16 (+1.68, +2.65) | 56.2 | -30.3 (-33.2, -27.6) | 49.7% | 1,536 | 0.051 / 0.053 |
| ms-r01 | 13.86 | -0.13 (-0.19, -0.06) | 85.06 | -0.13 (-0.20, -0.07) | 85.1 / 58.6 / 42.4 / 27.0 / 12.1 | 76.69 | +0.00 (-0.00, +0.01) | 86.4 | -0.1 (-0.7, +0.5) | 60.3% | 1,568 | 0.092 / 0.095 |
| ms-r03 | 13.90 | -0.09 (-0.14, -0.03) | 85.09 | -0.10 (-0.16, -0.04) | 85.1 / 58.6 / 42.5 / 27.0 / 12.1 | 76.69 | +0.00 (-0.00, +0.01) | 86.6 | +0.1 (-0.4, +0.7) | 59.4% | 1,572 | 0.092 / 0.095 |
| ms-r30 | 14.16 | +0.17 (+0.09, +0.24) | 85.34 | +0.15 (+0.07, +0.23) | 85.3 / 58.6 / 42.5 / 27.0 / 12.1 | 76.68 | -0.01 (-0.02, -0.00) | 86.6 | +0.1 (-0.6, +0.9) | 58.6% | 1,567 | 0.093 / 0.095 |
| ms-simw | 13.66 | -0.33 (-0.41, -0.24) | 85.02 | -0.16 (-0.23, -0.10) | 85.0 / 58.6 / 42.5 / 27.0 / 12.1 | 76.68 | -0.01 (-0.02, -0.00) | 86.4 | -0.1 (-0.7, +0.6) | 59.5% | 1,570 | 0.087 / 0.090 |
| ms-lle | 13.90 | -0.09 (-0.15, -0.02) | 85.07 | -0.11 (-0.18, -0.04) | 85.1 / 58.6 / 42.4 / 27.0 / 12.1 | 76.69 | +0.00 (-0.00, +0.01) | 86.5 | +0.0 (-0.6, +0.7) | 59.4% | 1,549 | 0.076 / 0.079 |
| ms-voronoi | 8.53 | -5.46 (-5.77, -5.17) | 58.48 | -26.70 (-27.58, -25.83) | 58.5 / 48.4 / 39.6 / 26.6 / 12.1 | 77.09 | +0.40 (+0.24, +0.57) | 70.7 | -15.8 (-18.1, -13.7) | 77.2% | 1,570 | 0.117 / 0.120 |
| ms-aniso | 13.96 | -0.03 (-0.12, +0.04) | 85.19 | -0.00 (-0.09, +0.10) | 85.2 / 58.6 / 42.4 / 27.0 / 12.1 | 76.67 | -0.02 (-0.04, -0.01) | 86.1 | -0.4 (-1.1, +0.3) | 56.4% | 1,569 | 0.098 / 0.101 |
| opt-stress5 | 4.67 | -9.32 (-9.68, -8.94) | 43.60 | -41.59 (-42.56, -40.61) | 43.6 / 38.7 / 34.1 / 24.6 / 11.6 | 73.76 | -2.93 (-3.32, -2.58) | 57.1 | -29.4 (-31.8, -26.8) | 75.6% | 1,590 | 0.234 / 0.238 |
| opt-stress15 | 4.55 | -9.44 (-9.82, -9.05) | 42.24 | -42.95 (-43.96, -41.97) | 42.2 / 37.6 / 33.2 / 24.2 / 11.5 | 72.49 | -4.20 (-4.59, -3.79) | 56.4 | -30.1 (-32.6, -27.5) | 77.3% | 1,615 | 0.433 / 0.437 |
| opt-umap10 | 7.77 | -6.22 (-6.60, -5.85) | 53.04 | -32.15 (-33.15, -31.22) | 53.0 / 46.6 / 39.8 / 27.0 / 12.2 | 77.27 | +0.58 (+0.34, +0.82) | 66.4 | -20.1 (-22.6, -17.6) | 74.1% | 1,619 | 0.601 / 0.607 |

### MONET

| Arm | B15 | Δ B15 (95% CI) | Top 0.1% | Δ Top 0.1% | Wider 15 / 100 / 400 / 2k / 10k | R1% | Δ R1% | Leaves > 300 | Offline CPU-s (4M) | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ms10** | 17.51 | – | 93.39 | – | 93.4 / 79.3 / 71.7 / 56.4 / 24.1 | 89.56 | – | 59.8% | 1,178 | 0.099 / 0.111 |
| snap1 | 13.73 | -3.78 (-4.01, -3.53) | 92.84 | -0.55 (-0.71, -0.39) | 92.9 / 79.1 / 71.5 / 56.2 / 24.1 | 89.55 | -0.01 (-0.02, +0.01) | 55.6% | 1,153 | 0.053 / 0.061 |
| bary-sim | 7.97 | -9.54 (-9.97, -9.07) | 72.70 | -20.69 (-21.62, -19.82) | 72.7 / 69.3 / 65.4 / 54.0 / 23.3 | 89.68 | +0.12 (-0.28, +0.51) | 77.3% | 1,153 | 0.056 / 0.065 |
| ms-r01 | 17.34 | -0.17 (-0.27, -0.08) | 93.36 | -0.03 (-0.08, +0.01) | 93.4 / 79.3 / 71.7 / 56.3 / 24.1 | 89.56 | +0.00 (+0.00, +0.00) | 60.1% | 1,179 | 0.099 / 0.110 |
| ms-r03 | 17.36 | -0.14 (-0.23, -0.07) | 93.37 | -0.03 (-0.07, +0.01) | 93.4 / 79.3 / 71.7 / 56.4 / 24.1 | 89.56 | +0.00 (+0.00, +0.00) | 60.0% | 1,180 | 0.099 / 0.109 |
| ms-r30 | 17.64 | +0.13 (+0.05, +0.23) | 93.42 | +0.03 (-0.02, +0.08) | 93.4 / 79.3 / 71.7 / 56.4 / 24.1 | 89.56 | -0.00 (-0.00, +0.00) | 59.2% | 1,180 | 0.099 / 0.109 |
| ms-simw | 17.17 | -0.34 (-0.44, -0.24) | 93.33 | -0.06 (-0.10, -0.02) | 93.3 / 79.3 / 71.7 / 56.3 / 24.1 | 89.56 | +0.00 (+0.00, +0.00) | 60.2% | 1,181 | 0.097 / 0.110 |
| ms-lle | 17.33 | -0.18 (-0.28, -0.10) | 93.37 | -0.03 (-0.07, +0.02) | 93.4 / 79.3 / 71.7 / 56.4 / 24.1 | 89.56 | +0.00 (+0.00, +0.00) | 60.3% | 1,163 | 0.090 / 0.100 |
| ms-voronoi | 13.88 | -3.63 (-3.92, -3.36) | 81.01 | -12.38 (-13.17, -11.71) | 81.0 / 75.9 / 70.7 / 56.5 / 24.2 | 89.38 | -0.18 (-0.33, -0.04) | 91.1% | 1,180 | 0.132 / 0.144 |
| ms-aniso | 17.60 | +0.09 (+0.01, +0.18) | 93.41 | +0.02 (-0.06, +0.08) | 93.4 / 79.2 / 71.7 / 56.3 / 24.1 | 89.56 | +0.00 (-0.01, +0.01) | 57.2% | 1,183 | 0.114 / 0.123 |
| opt-stress5 | 8.83 | -8.68 (-9.05, -8.28) | 71.88 | -21.51 (-22.46, -20.69) | 71.9 / 69.7 / 67.1 / 55.4 / 23.9 | 87.87 | -1.69 (-2.08, -1.35) | 90.6% | 1,197 | 0.251 / 0.265 |
| opt-stress15 | 8.42 | -9.09 (-9.47, -8.69) | 70.58 | -22.81 (-23.75, -21.97) | 70.6 / 68.4 / 66.0 / 54.8 / 23.8 | 87.29 | -2.27 (-2.68, -1.90) | 91.0% | 1,222 | 0.443 / 0.461 |
| opt-umap10 | 12.87 | -4.64 (-5.02, -4.25) | 78.52 | -14.87 (-15.69, -14.12) | 78.5 / 75.1 / 71.1 / 56.9 / 24.1 | 89.22 | -0.34 (-0.60, -0.11) | 90.1% | 1,220 | 0.622 / 0.637 |

### MiniLM

| Arm | B15 | Δ B15 (95% CI) | Top 0.1% | Δ Top 0.1% | Wider 15 / 100 / 400 / 2k / 10k | R1% | Δ R1% | Leaves > 300 | Offline CPU-s (4M) | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ms10** | 10.13 | – | 77.72 | – | 77.7 / 49.5 / 33.9 / 22.1 / 10.6 | 70.92 | – | 60.5% | 617 | 0.079 / 0.085 |
| snap1 | 8.39 | -1.75 (-1.94, -1.57) | 75.76 | -1.97 (-2.26, -1.70) | 76.0 / 49.3 / 33.7 / 22.0 / 10.6 | 70.82 | -0.10 (-0.13, -0.07) | 48.0% | 592 | 0.033 / 0.038 |
| bary-sim | 2.68 | -7.45 (-7.79, -7.08) | 31.98 | -45.75 (-46.70, -44.79) | 32.0 / 29.7 / 26.5 / 19.7 / 10.2 | 72.25 | +1.32 (+0.78, +1.95) | 48.0% | 592 | 0.037 / 0.043 |
| ms-r01 | 10.07 | -0.06 (-0.13, +0.00) | 77.59 | -0.13 (-0.21, -0.05) | 77.6 / 49.5 / 33.9 / 22.1 / 10.6 | 70.93 | +0.00 (-0.00, +0.01) | 60.8% | 618 | 0.078 / 0.084 |
| ms-r03 | 10.08 | -0.05 (-0.11, +0.00) | 77.64 | -0.09 (-0.15, -0.01) | 77.6 / 49.5 / 33.9 / 22.1 / 10.6 | 70.92 | +0.00 (+0.00, +0.00) | 60.8% | 617 | 0.078 / 0.086 |
| ms-r30 | 10.23 | +0.09 (+0.03, +0.15) | 77.82 | +0.10 (+0.00, +0.19) | 77.8 / 49.5 / 33.9 / 22.1 / 10.6 | 70.91 | -0.01 (-0.02, -0.00) | 60.6% | 618 | 0.077 / 0.085 |
| ms-simw | 9.85 | -0.28 (-0.37, -0.20) | 77.51 | -0.21 (-0.30, -0.13) | 77.5 / 49.5 / 33.9 / 22.1 / 10.6 | 70.91 | -0.01 (-0.03, -0.00) | 60.6% | 619 | 0.073 / 0.081 |
| ms-lle | 10.06 | -0.07 (-0.14, -0.01) | 77.57 | -0.15 (-0.23, -0.08) | 77.6 / 49.5 / 33.9 / 22.1 / 10.6 | 70.92 | +0.00 (-0.00, +0.00) | 60.9% | 601 | 0.062 / 0.070 |
| ms-voronoi | 5.53 | -4.60 (-4.87, -4.34) | 47.66 | -30.07 (-30.91, -29.17) | 47.7 / 39.1 / 31.9 / 21.9 / 10.7 | 71.32 | +0.39 (+0.21, +0.57) | 70.4% | 620 | 0.102 / 0.112 |
| ms-aniso | 10.13 | -0.00 (-0.07, +0.07) | 77.70 | -0.03 (-0.13, +0.07) | 77.7 / 49.5 / 33.9 / 22.1 / 10.6 | 70.88 | -0.04 (-0.06, -0.02) | 58.7% | 619 | 0.084 / 0.091 |
| opt-stress5 | 3.15 | -6.98 (-7.32, -6.66) | 34.59 | -43.14 (-44.02, -42.20) | 34.6 / 30.3 / 26.9 / 20.1 / 10.2 | 68.61 | -2.32 (-2.69, -1.95) | 71.5% | 636 | 0.221 / 0.234 |
| opt-stress15 | 3.02 | -7.12 (-7.45, -6.79) | 33.44 | -44.28 (-45.19, -43.35) | 33.4 / 29.3 / 26.1 / 19.6 / 10.0 | 67.64 | -3.28 (-3.67, -2.93) | 75.2% | 658 | 0.420 / 0.435 |
| opt-umap10 | 5.00 | -5.13 (-5.46, -4.79) | 42.43 | -35.29 (-36.25, -34.31) | 42.4 / 37.6 / 32.3 / 22.5 / 10.8 | 71.61 | +0.68 (+0.41, +0.94) | 68.6% | 658 | 0.590 / 0.605 |

## What it shows

- **The ms10 family is flat.**
  - Ridge 0.01 / 0.03 / 0.30, similarity weights, LLE weights and the anisotropic squash all stay within ±0.35 points of `ms10` on B15, top 0.1%, R1% and the wider score. The one larger figure is `ms-aniso`'s topic retention on OpenAlex: −0.42, with an interval that includes 0.
  - `ms-r30` is the only arm whose B15 gain is significant on every space: +0.17 / +0.13 / +0.09. Its top-0.1% gain is significant only on OpenAlex (+0.15). That is about a tenth of the +1.5 bar.
  - `ms-simw` is consistently slightly worse (B15 −0.28 to −0.34). As T3 found for K and radius, the chart's settings are saturated.
- **Displacement is what costs accuracy.** A diagnostic on the 1,000 saved reference fixtures per space:
  - A centroid's nearest neighbour sits at only 8 to 15% of its median anchor distance. So `ms10`'s 0.45 × gap ball is tiny: the median point moves 0.02 to 0.03 median gaps from its centroid.
  - The anchor-Voronoi bound is about 7 times larger. `ms-voronoi`'s median point moves 0.12 to 0.14 median gaps.
  - Stress pushes 88 to 95% of points onto the cell boundary, and UMAP steps push 41 to 46%.
  - Points that leave their centroid's tight cluster mix with the neighbouring cells' points. That costs top 0.1% (−12 to −45 points) and B15 (−3.6 to −10).
  - `bary-sim` (no cell at all) is worst on top 0.1%. It is the only arm that raises R1% (+1.3 to +2.2 on OpenAlex and MiniLM), consistent with T3's finding that broad recall comes from centroid positions, not the micro-chart.
- **The eight-start race's +4.3 points are not reachable this way.**
  - On OpenAlex, 5 and 15 SMACOF steps change B15 by −9.3 and −9.4, and 10 UMAP steps by −6.2. That is 0% of the race's gain, at 0.21, 0.40 and 0.56 to 0.62 ms per query against the race's ~90 ms.
  - The two runs differ in more than the rule. The race places against all 4M fitted references (L1 pq32 tiles), so its anchors are fitted neighbours at reference spacing. Here the anchors are 262K centroids, each standing for ~15 rows. Stress against centroid distances asks a point to sit as far from its own centroid as from the next one, which is the cell boundary.
  - So the race's gain belongs to a denser anchor layer. It does not come from a better local rule over 15 centroids.
- **The Voronoi bound makes clumping worse.** Rows in leaves > 300 rise from 59 to 77% (OpenAlex), 60 to 91% (MONET) and 61 to 70% (MiniLM). The iterative arms are similar (69 to 91%).
  - Spreading points to cell edges stacks them on the shared faces between cells. Q7's rule then settles on a coarser grid, with fewer, larger leaves.
  - The only even-ward arm with neutral accuracy is `ms-aniso`: −2.8 / −2.6 / −1.8 points in leaves > 300, about a quarter of the −10 bar.
  - `snap1` drops leaves > 300 by 4 to 16 points (−15.7 / −4.2 / −12.5), but only because coincident points trick the leaf rule into a finer grid. It also loses 1.8 to 3.8 points of B15 and 0.6 to 2.0 of top 0.1%, which is a significant regression.
- **Cost is not the issue.** Every arm is within 0.95× to 1.09× of `ms10`'s offline CPU, because the shared Gram dominates. Every arm except `opt-umap10` is under 0.5 ms p95 single-threaded (the next highest is `opt-stress15`, 0.44–0.46 ms).

**opt-umap10 over the latency limit.**
- As measured, its single-threaded client p95 is 0.61 / 0.64 / 0.61 ms, over the plan's 0.5 ms promotion limit. Every other arm is at or under 0.46 ms.
- Almost all of that is numpy's cost per call at a batch of one: 40 bisection steps and 10 gradient steps, each made of many tiny array operations.
  - It adds about 510 µs per query over `ms10` at a batch of one.
  - In the offline batched run the same arm costs 17 to 21 µs per row against 6.5 to 8.5 µs for `ms10`, an extra 10 to 12 µs.
  - So about 98% of the excess is per-call overhead, not arithmetic. A compiled or vectorized client would run it in tens of microseconds.
- This changes nothing here, because `opt-umap10` fails the accuracy bar by 6 to 35 points.

## Cost

- **Timing conditions.** The machine never went quiet: Q25's GPU fit alone holds about 1.2 cores. Every timing was taken holding `timed.lock`, three repeats in one hold, after waiting for the quietest window (20 minutes, later 5).
  - The background is recorded per repeat in `timing/*.json`. None of the runs is clean by the plan's under-1-core rule.
  - Offline background: OpenAlex 2.4–5.3 cores (the repeat `offline-r2`; the first set ran beside about 10 cores and was set aside), MONET 1.15–1.21, MiniLM 1.19–1.36.
  - Latency background: OpenAlex 2.2–3.6, MONET 9.3–9.7, MiniLM 14.4–14.7 cores.
  - Single-threaded latency barely moves with load. OpenAlex `opt-umap10` p95 is 0.621 ms in the quiet pre-marker check and 0.607 ms here, and the three repeats agree within a few µs.
- **Offline throughput** was timed on the first 1M references with 10 processes, and the table scales it ×4.
  - Shared prep (vector read, Gram, cosines) is 90% or more of every arm's cost: 1,536 / 1,152 / 592 CPU-s per 4M, 167 / 129 / 65 s wall.
  - Totals are within 0.96× to 1.07× of `ms10` for every arm. The production pass with all 13 arms, at nice 10 beside other jobs, gave the same ratios.
- **CPU used:** 6.3 core-hours of the 25 ceiling, over 71 jobs with no failures. That covers placement (3 Stage 0 + 3 Stage 1 passes), 39 scorings, 6 wider-score jobs, the timing runs and the qualification checks.
- **GPU:** none.
- **Disk:** peak about 1.3 GB new (fixtures 0.6 GB plus one space's 13 × 48 MB arrays), 649 MB retained. /data2 never fell below 194 GiB free.
- Stage 2 was not run.

## Assets

- `gsv:/data2/latent-basemap-research/local-placement-20261121/per-query/<ds>/<arm>.{npz,wide.npz,occupancy.json}`: per-query scores for 13 arms × 3 spaces.
- `gsv:.../local-placement-20261121/stage{0,1}/<ds>/place.json` and `<arm>.query.npy`. The 4M reference arrays were deleted after scoring; they are reproducible bitwise from the saved anchors.
- `gsv:.../local-placement-20261121/timing/{offline,latency-clean,latency-check}-<ds>.json`, plus `qualify.json`, `report.json` and `cpu-ledger.jsonl`.
- Code: `gsv:~/code/latent-basemap/experiments/local_placement_20261121/` (`arms.py`, `lp.py`, `tables.py`, `lane.sh`, `stage1.sh`, `lockrun.sh`).
- Process log: `logs/process/2026-11-21_local-placement.md`.
