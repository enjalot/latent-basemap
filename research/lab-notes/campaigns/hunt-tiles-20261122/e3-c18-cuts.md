# E3: map-aligned container cuts over the 2^18 centroids

Plan: `latent-labs/guides/plan-cluster-cuts-c18-20261122.md`. Code: `gsv:~/code/latent-hunt-lab-tiles/pipeline/cluster/regroup_c18.py` and `regroup_c18_curve.py`, on branch `tiles-20261122`. Outputs: `gsv:/data2/hunt-lab/cluster/work/e3/`.

## Rules fixed before any E3 score was seen (2026-11-22, about 1:45 PM Eastern)

These were committed to the branch before the first run (`regroup_c18.py` docstring).

- **Micro-cells:** 16,384 (M16K). Made by mass-weighted 3D k-means on the live 2^18 positions (sklearn `KMeans`, `n_init = 1`, seed 0).
- **Map weight:** `mapw = exp(-(d / sigma)^2)`, where sigma is the median length of all 3D 15-NN edges in the graph being cut.
- **`cos_norm` (L-blend):** `(cos - min edge cos) / (1 - min edge cos)` over the union edges.
- **Agglomerative arms:** two linkages, Ward on unit V and average linkage on cosine. Both use 3D 15-NN connectivity, and each runs unbalanced and with `balance_map`.
- **Ranking of recipes:** by the number of pass-bar criteria met:
  - fill ≥ 4.5%, one-piece ≥ 50%, home ≥ 92, wrap ≤ 3.2, 32³ purity ≥ 90;
  - true-15 ≥ 88, Gini ≤ 0.30, smallest container ≥ 20,000 images;
  - k in [135, 165].

  Ties go to the higher one-piece share, then the higher top-0.1%.
- **Direct 2^18 Leiden:** the top two Leiden recipes (L-map, L-skel-cos or L-blend variants) at k ≈ 150, by that ranking.
- **Experiment 1 winner** (used for the naming read, level 2, Experiment 3 and Experiment 4 regroup): the top recipe at k ≈ 150 by that ranking, excluding the D (Voronoi) control family. Level 2 also runs on the second-ranked recipe and on `c18-D-map-150`.
- **Cohesion:** the exact mean cosine of each image's unit PCA-768 vector to its container's mean vector, which is |sum of unit vectors| / count. It comes from per-2^18-node (and per-fine-node) vector sums made in one pass over `pca768`. Baseline cuts that do not follow node boundaries are summed in the same pass.

### Naming-audit criterion (written before reading any names)

A container counts as **two unrelated subjects joined** when its images come from at least two groups that do not belong together. Each group must hold at least 15% of the container's images. The steps:

1. **Groups.** A container's composition is read from the named 2,049 sub-containers of today's world (`labels-l2` with the flat world's names). These names were already made and read. That gives every cut, b98 included, the same evidence and the same vocabulary.
2. **Categories.** Each named sub-container is assigned one of 11 categories, once, by one Haiku 5.5 call per batch of names. The assignment is saved and used for every cut. The categories:
   1. people and portraits;
   2. animals;
   3. nature and landscape;
   4. architecture and interiors;
   5. vehicles;
   6. food and drink;
   7. products and objects;
   8. fashion and apparel;
   9. art, illustration, graphics, text and maps;
   10. events, crowds and sports;
   11. technology and screens.
3. **Join.** A container is a join if two or more categories each hold ≥ 15% of its images, and at least one such pair is not on this list of adjacent pairs that read as one genre:
   - architecture and interiors + products and objects (furniture and fixtures);
   - people + fashion (models);
   - people + events (crowds, ceremonies);
   - nature + architecture (towns and buildings in landscapes);
   - food + products (kitchenware);
   - products + technology.
4. **Read.** For the Experiment 1 winner and `c18-D-map-150`, the Haiku names and captions of the new containers are read beside the composition. The 15 lowest-cohesion containers are spot-checked. Any disagreement between the read and the rule is reported, but the count that is compared is the rule's.

b98's earlier figure (6 of 98) came from my reading of its four largest sub-containers. Under this rule b98 is recounted, so the old and new numbers are reported side by side.

---

# Results (run 2026-11-22, 1:45 to 2:50 PM Eastern, gsv CPU only)

## Verdict

**No single cut passes every line of the Level-1 bar.** Two map-aligned cuts pass 8 of 9 of the counted criteria. They fail different ones:

- **`c18-L-skel-cos-p1q0-150`** (Leiden on M16K micro-cells, 3D 15-NN skeleton with cosine weights). Fails **home** (86.6 against 92). Its top-0.1% is 64.81, just under the 65 target.
- **`c18-D-map-bal-150`** (3D k-means with map-aware balance, the control family). Fails **one-piece** (46.4% against 50%).

Both are far better shaped than today's 145, and both cost a little on neighbours:

| | today 145 | L-skel-cos p1q0 | D-map-bal |
| --- | ---: | ---: | ---: |
| fill | 2.23% | 5.42% | 5.08% |
| one piece | 1.4% | 50.3% | 46.4% |
| 32³ purity | 79.4% | 94.0% | 94.0% |
| wrap | 4.22 | 2.31 | 2.86 |
| true-15 | 89.65 | 89.26 (−0.4) | 88.44 (−1.2) |
| top-0.1% | 68.62 | 64.81 (−3.8) | 63.71 (−4.9) |

**The Haiku join count does not separate any of the cuts.** Under the fixed rule, every level-1 cut, today's included, has 24 to 34% "joins". The rule measures coarse category mixing, not the gross failures the b98 read counted.

**Recommendation for the owner's choice:**

- **Level 1:** `c18-L-skel-cos-p1q0-150-m16k`, with `c18-D-map-bal-150-m16k` as the alternative if home agreement matters more than one-piece shells.
- **Level 2:** inside-container 3D k-means (`--l2-kmeans`).
- **Frame:** M1 (UMAP top) for now. The net-c100 frame recovers top-0.1% fully but halves the one-piece share (details in Experiment 3).

## Stage 0 (gate passed)

| check | plan | this run |
| --- | --- | --- |
| images > 1 spacing from node mean: 2^18 anchors | 0.00% (p99 0.0004) | 0.00% (p50 0.0000, p90 0.0001, p95 0.0002, p99 0.0004) |
| … 2,049 sub-containers | 12.0% (p99 0.385) | 12.01% (p99 0.3849) |
| … 2^16 centroids | 8.14% (p99 0.300) | **8.16%** (p99 0.3002); the coordinator's check also gave 8.16 |
| today-145 | true-15 89.65, fill 2.23%, home 67.25, one piece 2 | exact: 89.65, 2.23%, 67.25, 2 |
| top-0.1%, full vs `[:, ::10]` on today | within 0.02 | full 68.62, strided 68.64 (the plan's 68.64 was strided; all E3 numbers are full) |
| c18-D-map-150 (2^18 nodes, k-means `n_init = 4`) | fill ≥ 4.5, one piece ≥ 40%, true-15 ≥ 88 | fill **4.73** (plan 4.90), one piece 70 (46.7%), true-15 88.26, home 97.55 (plan 97.10), top-0.1% 63.79 (plan 63.26), wrap 3.04 (plan 3.09) |
| pure 3D Voronoi 150 (400K-row sample) | fill 4.69, 63 one piece | fill 4.75, 57 one piece, home 97.24, true-15 88.28 (matches the coordinator's check; the plan's sample differed) |

The small differences on c18-D-map-150 come from k-means initialisation; the gate holds either way.

Micro-cells (M16K): 16,384 cells, a median of 751 images per cell. Scatter p99 is 0.0037 (the plan's limit is < 0.015), with 0.00% of images > 1 spacing from their cell. Built in 107 s.

## 1. Master table (level 1; E1/E2 baselines, Experiments 1 and 4)

Cohesion is the exact mean cosine to the container mean (PCA-768). Purity is the 32³ voxel purity, with the median number of containers per voxel in brackets. "Pass" counts the 9 pre-registered criteria. ARI is the 2-seed stability on a 1M-row sample. Wall time is the cut only; scoring takes about 5 s per cut. All cuts are on M16K micro-cells unless marked.

| cut | k | true-15 | top-0.1% | cohesion | home | fill | one piece | wrap | purity | size min / median / max | Gini | pass | ARI | cut s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| today-145 | 145 | 89.65 | 68.62 | 0.4454 | 67.2 | 2.23 | 1.4% | 4.22 | 79.4 (15) | 36K / 126K / 312K | 0.280 | 4 | | |
| b98 (e2-B-a1.00-150) | 98 | 89.47 | 68.00 | 0.3876 | 75.9 | 2.50 | 2.0% | 4.09 | 82.1 (13) | 42K / 191K / 422K | 0.291 | 3 | | |
| E2 c16 D-map-150 | 150 | 86.46 | 60.82 | 0.4183 | 81.5 | 2.97 | 1.3% | 3.37 | 80.9 (15) | 8.6K / 123K / 331K | 0.235 | 2 | | |
| c18-D-map-150 (2^18 nodes) | 150 | 88.26 | 63.79 | 0.4313 | 97.5 | 4.73 | 46.7% | 3.04 | 94.2 (1) | 12K / 124K / 343K | 0.271 | 7 | | 2 |
| pure 3D Voronoi 150 (rows) | 150 | 88.28 | 63.18 | | 97.2 | 4.75 | 38.0% | 3.04 | 93.7 (1) | 5.3K / 127K / 325K | 0.254 | 7 | | |
| D-map | 150 | 88.51 | 63.80 | 0.4329 | 97.7 | 4.95 | 44.7% | 2.92 | 94.2 (1) | 15K / 119K / 328K | 0.270 | 7 | 0.742 | 0.4 |
| **D-map-bal** | 138 | 88.44 | 63.71 | 0.4248 | **97.0** | 5.08 | 46.4% | 2.86 | 94.0 (1) | **40K** / 130K / 297K | **0.218** | **8** | | 0.2 |
| L-map | 151 | 88.97 | 64.75 | 0.4305 | 90.9 | 5.05 | 50.3% | 2.35 | 95.3 (1) | 26K / 123K / 305K | 0.325 | 7 | | 70 |
| **L-skel-cos p1 q0** | 147 | **89.26** | 64.81 | 0.4302 | 86.6 | **5.42** | **50.3%** | 2.31 | 94.0 (1) | 36K / 124K / 309K | 0.265 | **8** | 0.820 | 83 |
| L-skel-cos p2 q0 | 150 | 89.45 | 65.46 | 0.4316 | 87.2 | 5.29 | 46.7% | 2.34 | 94.1 (1) | 32K / 117K / 301K | 0.306 | 6 | | 80 |
| L-skel-cos p1 q1 | 150 | 89.12 | 64.74 | 0.4276 | 90.9 | 5.15 | 46.7% | 2.33 | 95.0 (1) | 15K / 122K / 297K | 0.328 | 5 | | 68 |
| L-skel-cos p2 q1 | 149 | 88.92 | 64.65 | 0.4263 | 89.5 | 5.44 | 47.7% | 2.33 | 94.0 (1) | 15K / 121K / 296K | 0.321 | 5 | | 61 |
| L-blend a 0.75 | 148 | 89.38 | **65.69** | 0.4330 | 88.1 | 4.92 | 32.4% | 2.31 | 94.8 (1) | 9.0K / 118K / 388K | 0.317 | 5 | | 125 |
| L-blend a 0.9 | 151 | 89.00 | 65.30 | 0.4339 | 88.7 | 5.00 | 42.4% | 2.31 | 95.2 (1) | 9.0K / 114K / 424K | 0.322 | 5 | | 134 |
| ward (Ward on V) | 150 | 88.50 | 63.56 | 0.4302 | 75.3 | 5.15 | 52.7% | 2.10 | 87.7 (2) | 29K / 111K / 658K | 0.294 | 7 | 1.000 | 1.2 |
| ward-bal | 156 | 88.41 | 63.12 | 0.4357 | 76.8 | 5.04 | 51.3% | 2.16 | 87.4 (2) | 39K / 117K / 287K | 0.253 | 7 | | 1.3 |
| average-cosine | 150 | 98.18 | 93.14 | 0.0433 | 5.0 | 1.95 | 2.7% | 3.62 | 98.0 (1) | 111 / 1.4K / 17.7M | 0.978 | 3 | | 2 |
| average-cosine-bal | 165 | 87.80 | 62.49 | 0.4411 | 95.3 | 4.94 | 40.0% | 2.92 | 93.0 (1) | 12K / 111K / 334K | 0.259 | 6 | | 2 |
| L-skel-cos p1 q0, 2^18 direct (15-NN) | 891 | 81.22 | 40.71 | 0.5856 | 85.4 | 3.09 | 29.3% | 2.90 | 71.7 (2) | 2.2K / 19K / 69K | 0.324 | | | 211 |
| L-map, 2^18 direct (15-NN) | 18,213 | 63.12 | 6.03 | 0.7620 | 98.5 | 2.29 | 4.6% | 2.84 | 17.4 (10) | | 0.332 | | | 249 |
| L-skel-cos p1 q0, 2^18 direct (30-NN) | 148 | 88.73 | 63.33 | 0.4200 | 86.3 | 5.02 | 48.0% | 2.41 | 93.1 (1) | 23K / 119K / 306K | 0.323 | 6 | | 571 |
| L-map, 2^18 direct (30-NN) | 1,566 | 78.84 | 35.74 | 0.6373 | 95.3 | 2.68 | 17.2% | 2.93 | 63.9 (3) | | 0.336 | | | 746 |
| L-skel-cos p1 q0, k ≈ 300 | 296 | 86.81 | 58.09 | 0.5033 | 89.9 | 4.58 | 42.9% | 2.52 | 89.2 (1) | 17K / 64K / 158K | 0.258 | 3 | | 91 |
| ward, k ≈ 300 | 300 | 86.71 | 58.09 | 0.5014 | 75.8 | 4.23 | 38.0% | 2.20 | 82.5 (2) | 11K / 57K / 313K | 0.287 | 2 | | 1.2 |
| D-map, k ≈ 300 | 300 | 86.41 | 57.83 | 0.5011 | 97.2 | 4.24 | 39.3% | 3.03 | 90.3 (1) | 5.3K / 60K / 192K | 0.286 | 4 | | 0.3 |
| E4 regroup, L-skel-cos p1 q0 | 150 | 89.00 | 65.20 | 0.4327 | 89.6 | 4.88 | 41.3% | 2.46 | 94.1 (1) | 15K / 123K / 339K | 0.306 | | | 4 |
| E4 regroup, D-map | 150 | 88.29 | 63.08 | 0.4293 | 93.6 | 5.09 | 44.7% | 2.69 | 93.2 (1) | 5.3K / 123K / 305K | 0.270 | | | 0 |

Notes:

- **The two "direct 2^18" choices** were made by the pre-registered rule: L-skel-cos p1 q0 and L-map.
- **The 2^18 3D 15-NN graph has 839 connected components.** Measured: the largest holds 67% of images, and 17% of images sit in components under 20K. So Leiden cannot go below about 900 groups on it, whatever the resolution. This is why the plan's direct run could not reach k ≈ 150.
- **The 30-NN graph (114 components) was added as a labelled deviation.** On it, L-skel-cos reaches k = 148 but is slightly worse than the M16K run on every number. L-map's resolution search did not converge within the probe budget.
- **So direct 2^18 adds nothing over M16K micro-cells**, and costs 7 to 12 minutes per cut against 1 to 2.
- **Average-linkage cosine without balance collapses** into one 17.7M-image container (Gini 0.98). It is listed for completeness and left off the plot.
- **ARI:** the micro-cell Leiden is fairly stable across seeds (0.82), against 3D k-means at 0.74. Ward is deterministic (1.00).

## 2. Trade-off plots

![true-15 vs fill, and top-0.1% vs one-piece share](e3-curve.png)

- **The 2^18 frontier sits at fill 4.7 to 5.4 and one-piece 40 to 53%**, against 2.2 to 3.0% and 1 to 2% for every E1/E2 cut.
- **The price is on top-0.1%:** the frontier is 62.5 to 65.7, against today's 68.6. true-15 stays at 88.4 to 89.5, against 89.65.
- **Leiden on the cosine-weighted skeleton buys back about 1 point of top-0.1% and 0.8 of true-15 over Voronoi** at the same shape, at the cost of home (87 against 97).

## 3. Level 2 (~2,049): the flat web / desktop world

Inside each level-1 container, its 2^18 nodes are cut into `max(2, round(2049 × mass / N))` sub-containers. "same" uses the level-1 method inside the container; "kmeans" uses mass-weighted 3D k-means. For the D-map level 1, "same" is k-means, so its two rows are identical.

| level 2 | k | true-15 | top-0.1% | cohesion | home | fill | one piece | wrap | purity | size min / median / max | Gini |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| today-l2 (labels-l2) | 2,049 | 79.37 | 33.14 | 0.6877 | 56.1 | 1.38 | 0.3% | 5.71 | 42.8 (29) | 232 / 8.9K / 35K | 0.293 |
| L-skel-cos p1 q0 → same | 2,071 | 75.62 | 25.97 | 0.6452 | 83.7 | **2.62** | **18.7%** | 2.74 | 52.7 (3) | 236 / 8.5K / 33K | 0.308 |
| **L-skel-cos p1 q0 → kmeans** | 2,049 | 77.44 | 32.60 | 0.6525 | **96.8** | 2.45 | 11.8% | 3.13 | **59.6 (3)** | 155 / 8.0K / 42K | 0.358 |
| ward → same | 2,049 | **79.11** | **33.07** | **0.6720** | 78.7 | 2.41 | 9.9% | 2.82 | 55.2 (3) | 165 / 7.9K / 50K | 0.357 |
| ward → kmeans | 2,049 | 77.76 | 33.28 | 0.6562 | 92.5 | 2.41 | 10.1% | 3.09 | 59.7 (3) | 211 / 7.9K / 47K | 0.379 |
| D-map → kmeans | 2,048 | 77.14 | 32.23 | 0.6489 | 96.1 | 2.37 | 10.1% | 3.22 | 59.3 (3) | 155 / 8.0K / 42K | 0.364 |
| E4 labels-l2 split | 2,281 | 75.60 | 25.60 | 0.6576 | 85.0 | 2.34 | 8.8% | 3.00 | 51.2 (3) | 2.0K / 7.3K / 33K | 0.308 |

- **The flat world improves on every shape number with a 2^18 level 2:** home 56 → 79–97, fill 1.4 → 2.4–2.6%, one piece 0.3% → 10–19%, wrap 5.7 → 2.7–3.2, voxel purity 43 → 52–60.
- **The neighbour cost is small to moderate:** true-15 −0.3 to −3.8, top-0.1% −0.1 to −7.2.
- **Recommended for level 2: L-skel-cos p1 q0 → kmeans.** Home 96.8 and purity 59.6, for −1.9 true-15 and −0.5 top-0.1%.
- **Watch the small sub-containers:** the smallest are 155 to 240 images (Gini 0.36). A minimum-size merge should be added before a build.
- **Leiden inside containers ("same") gives the most one-piece shells** (18.7%), but loses 7 points of top-0.1%.

## 4. Global frames (Experiment 3; the 302K Lance fine centroids)

The fine anchors are tight on all three maps: 0.00% of images sit > 1 spacing from their fine centroid, with p99 of 0.0003 (umap-s0), 0.0001 (net) and 0.0003 (q25). Same cut recipes, same queries and truth. The winner recipe is L-skel-cos p1 q0, run on 16,384 micro-cells built from each frame's own fine positions.

| frame | cut | k | true-15 | top-0.1% | cohesion | home | fill | one piece | wrap | purity | Gini |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| umap-s0 (control) | D-map | 150 | 88.44 | 63.54 | 0.4222 | 97.6 | 5.51 | 45.3% | 3.01 | 90.7 (1) | 0.296 |
| umap-s0 | L-skel-cos | 151 | 89.38 | 65.40 | 0.4290 | 86.4 | 5.57 | 47.7% | 2.16 | 89.7 (1) | 0.289 |
| net-c100 | D-map | 150 | 90.01 | 68.63 | 0.4466 | 98.6 | 3.99 | 14.7% | 2.15 | 96.9 (1) | 0.282 |
| net-c100 | L-skel-cos | 149 | 90.08 | **68.71** | 0.4423 | 94.1 | 4.30 | 22.8% | **1.98** | 96.8 (1) | 0.305 |
| q25 | D-map | 150 | **90.75** | 68.49 | 0.4335 | 98.6 | 3.27 | 15.3% | 2.29 | **99.0 (1)** | 0.370 |
| q25 | L-skel-cos | 148 | 90.45 | 67.66 | 0.4377 | 96.5 | 3.65 | 27.0% | 2.15 | 97.6 (1) | 0.313 |

- **The UMAP top is the cause of the top-0.1% gap.** On the net-c100 or q25 frame, a map-aligned cut reaches top-0.1% of 67.7 to 68.7 (today 68.62) and true-15 of 90.0 to 90.8, above today's 89.65.
- **The cost is shape:** one-piece falls to 15–27% and fill to 3.3–4.3%. Voxel purity and wrap get better. Those frames pack images into thinner, more interleaved forms, so a container is compact in purity terms but broken up as a g = 16 shell.
- **The conditional naming check was not triggered.** The plan's condition was top-0.1% ≥ +2.0 "at equal or better shape". top-0.1% rose +3.3 to +5.1, but the one-piece share is about half.

## 5. Naming audit

**Spend:** sub-container categories $0.0437; two naming runs at $0.0767 (L-skel-cos) and $0.0779 (D-map), each captions plus names with Haiku 5.5. Runs: `gsv:/data2/hunt-lab/naming/e3-c18-L-skel-cos-p1q0-150-m16k/` and `gsv:/data2/hunt-lab/naming/e3-c18-D-map-150/`. Per-cut lists: `gsv:/data2/hunt-lab/cluster/work/e3/audit.json`.

**The rule** (fixed before reading) gives these counts of containers with ≥ 2 non-adjacent categories each ≥ 15%:

| cut | k | joins (rule) | share | mean per-container cohesion |
| --- | ---: | ---: | ---: | ---: |
| today-145 | 145 | 41 | 28.3% | 0.4454 (pooled) |
| b98 | 98 | 30 | **30.6%** (6 of 98 = 6.1% by the earlier read) | 0.3876 |
| E2 c16 D-map | 150 | 45 | 30.0% | 0.4183 |
| c18-D-map-150 (named) | 150 | 43 | 28.7% | 0.4313; per-container mean 0.4534 |
| pure 3D Voronoi | 150 | 44 | 29.3% | |
| D-map-bal | 138 | 38 | 27.5% | 0.4248 |
| L-map | 151 | 44 | 29.1% | 0.4305 |
| **L-skel-cos p1 q0 (named)** | 147 | 46 | 31.3% | 0.4302; per-container mean 0.4396 |
| L-skel-cos p2 q0 / p1 q1 / p2 q1 | 150 / 150 / 149 | 42 / 49 / 49 | 28.0 / 32.7 / 32.9% | |
| L-blend a 0.75 / 0.9 | 148 / 151 | 43 / 47 | 29.1 / 31.1% | |
| ward / ward-bal | 150 / 156 | **36** / 41 | **24.0** / 26.3% | 0.4302 / 0.4357 |
| E4 regroup L-skel / D-map | 150 / 150 | 50 / 46 | 33.3 / 30.7% | |
| net-c100 D-map / L-skel | 150 / 149 | 40 / 42 | 26.7 / 28.2% | 0.4466 / 0.4423 |
| k ≈ 300: L-skel / ward / D-map | 296 / 300 / 300 | 74 / 83 / 80 | 25.0 / 27.7 / 26.7% | 0.503 / 0.501 / 0.501 |

- **Under one rule, every cut sits at 24 to 34%, today's included**, so the rule does not tell the cuts apart.
- **What it mostly flags is genre mixes, not gross joins.** Examples: cityscapes with taxis (architecture + vehicles), wildlife photos with animal illustrations (animals + art), weddings (people / fashion / events).
- **b98 under the same rule is 30.6%,** not the 6.1% my earlier read gave. That earlier figure counted only obvious two-subject containers from the four largest sub-containers.
- **Cohesion barely moves** across level-1 cuts at k ≈ 150 (0.42 to 0.45 pooled). b98 is the lowest at 0.388, because its containers are the largest.

**The read** (the 15 lowest-cohesion containers of each named cut; a join is two plainly unrelated subjects named by Haiku or present in the sub-container mix at ≥ about 10%):

- **L-skel-cos p1 q0: 2 of 15.**
  - 76 "Printed nature-motif cushions": beetles 12%, shellfish platters 12%, cushions 11%, butterflies 9%.
  - 99 "Paper craft tutorials": Christmas trees 12%, cabochon studs 12%, Easter eggs 8%, bow ties 8%.

  The other 13 are coherent (blossoms, sculptures, plants, machinery, songbirds, marinas, and so on). Borderline cases not counted: 91 (rolled fabric with metal tube stock), and 33 (devices with 7% pianists).
- **c18-D-map-150: 3 of 15.**
  - 115 "Boxes and makeup compacts": gift boxes and chests with lipstick.
  - 102 "Isolated winged insects": with 10% shellfish platters.
  - 134 "Spacesuited astronauts in orbit": with carved statues and cemetery headstones.
- **Comparison with b98's read:** that read found 6 of 98 across all containers. The read here covers only the worst 15 of each cut. Extrapolating, both new cuts are at or below b98's rate, and the skeleton cut has fewer gross joins than the Voronoi control among its weakest containers. That is a small-sample read, not a measured rate.

## 6. Experiment 4 (spatially split labels-l2)

- **Majority vote of each 2^18 node to labels-l2** keeps 82.25% of images in their sub-container. Intersecting `(labels-l2, A18)` instead gives 1,128,745 pieces, so the majority was used.
- **Splitting each sub-container's nodes by 3D 15-NN components** gives 36,004 components. 2,281 hold ≥ 2,000 images and are kept; the rest are absorbed by boundary contact.
- **39.5% of images change sub-container.** "Repairing" labels-l2 is close to a re-cut, so it is not a cheap path: the sub-worlds would need rebuilding anyway.
- **Level 2 after the split** is worse than any clean 2^18 level 2 (true-15 75.6, top-0.1% 25.6, home 85.0, one piece 8.8%).
- **Regrouped to 150,** it reaches about 90% of the 2^18 level-1 shape (fill 4.9 to 5.1, one piece 41 to 45%) with the same neighbour numbers.

**Answer:** spatial repair of labels-l2 does not save work and scores worse at level 2. A clean two-level cut over 2^18 is better.

## 7. Recommendation for the owner (stop gate: nothing rebuilt)

- **Level 1:** `c18-L-skel-cos-p1q0-150-m16k`, 147 containers. Of the cuts with ≥ 50% one-piece shells, it has the highest true-15 (89.26) and fill (5.42%), with wrap 2.31 and ARI 0.82.
  - Its weak point is home 86.6. If "your own container's centre is the nearest" matters for the game, take `c18-D-map-bal-150-m16k` instead: home 97.0, Gini 0.22, smallest container 40K, one-piece 46%, true-15 88.44.
- **Level 2:** 3D k-means inside each level-1 container (`c18-L-skel-cos-p1q0-150-m16k--l2-kmeans`), with a minimum-size merge added (smallest today is 155 images). Leaves are the 2^18 centroids themselves, about 74 images each, as `world-monet-v1-leaf18` already uses. Leaf16-sized leaves can be merged from 2^18 inside each sub-container.
- **Frame:** stay on M1 for this rebuild. Moving to net-c100 is the way to recover top-0.1% (+3.9 to 68.7) and true-15 (+0.8), but it costs half the one-piece shells on this scorer. That is a separate owner decision, best judged by looking at the net-c100 map in the prototype first.
- **Rebuild estimate** (not run): a new three-level world over 2^18 (147 containers, about 2,049 sub-containers, 2^18 leaves). The existing `monet_regroup_world.py` cannot be reused, because it regroups old sub-containers; this is `monet_world.py` driven by the new labels.
  - World and sidecars: on the scale of `world-monet-v1-leaf18`, so about 1.3 GB of bundle plus about 0.35 GB of sidecars.
  - Time: about 30 to 60 minutes of CPU, judging from the v1 19.3M builds and the 104M build (47 + 14 minutes at 5× the images).
  - Tiles for the three tiers: web about 0.26 GB, mobile about 0.24 GB, desktop about 0.88 GB, and about 1.2 CPU-hours.
  - Names for about 2,200 groups: about $0.85 at the measured $0.077 per 147 groups.
  - Total: about 3 GB of disk and 2 to 3 CPU-hours.

## Budget

- **CPU:** about 2.6 core-hours (E3 units 2.5 h, plus about 0.1 h of interactive scoring and audits) of the 30 ceiling.
- **GPU:** 0 hours; the lease was not taken.
- **Disk:** peak about 5.4 GiB in `work/e3`, **briefly above the 5 GiB ceiling.** Most of it was 45 row-label arrays saved as int32. They were rewritten as int16 at about 2:45 PM Eastern, bringing `work/e3` to 3.9 GiB; with the naming runs, 4.0 GiB now. `/data2` has 246 GiB free.
- **Dollars:** $0.1983 of the $0.30 ceiling.
