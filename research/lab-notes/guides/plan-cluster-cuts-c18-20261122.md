# Plan: map-aligned cluster cuts over 2^18 centroids (E3)

Written 2026-11-22. For an executing agent. **CPU only (0 GPU hours)** plus up to **$0.30** of OpenRouter naming calls. Owner decision (2026-11-22): *"I'm ok with splitting on 2^18."*

**Why.** `E1` and `E2` ([e1-e2-regroup.md](../research/campaigns/hunt-tiles-20261122/e1-e2-regroup.md)) concluded that the 3D map itself caps container box fill near 3% and prevents single-piece shells. A post-run audit found that this wall was caused by **two experimental confounders**, not by the map's geometry:

1. **Node/map misalignment (primary confounder).** `M1`'s chained map (`coords3d.f32.npy`) places every image inside a tiny `micro_source10` ball around its **`2^18` centroids** (`top15-18[:, 0]`). Neither node set `E1`/`E2` cut aligns with `2^18`:
   - The **2,049 sub-containers** (`labels-l2`, built on an independent `q10` 38,668-centroid fit) have **12.0%** of images sitting more than one full container spacing (`0.065`) from their sub-container's mean map position (`p99 = 0.385`).
   - The **65,536 `2^16` centroids** (`assign-16`, an independent `levels/16` fit) have **8.14%** of images sitting more than one full container spacing from their centroid's mean map position (`p99 = 0.300`).
   - The **`2^18` centroids** (`top15-18[:, 0]`) have **0.00%** of images > 1 spacing away (`median = 0.0000`, `p90 = 0.0001`, `p95 = 0.0002`, `p99 = 0.0004`).

   Because 8–12% of each `sub` or `2^16` node's images scatter across UMAP seams, *any* cut over those nodes inherits long spatial tails that stretch the 0.5–99.5% bounding box, cap `fill` at 2–3%, break single-piece shells, and pile a median of **15 containers into the same `32³` global voxel**.

2. **Vector-space `balance()` fighting map-space Leiden in Arm B (and graph shatter in Arm C).** In `regroup.py`, `balance()` copied `F4`'s vector-space rule: dwarfs (`< 0.3 × mean`) merged by **PCA-768 cosine** (not 3D map distance) and giants (`> 2.5 × median`) split by **PCA-768 spherical k-means**. On the map-weighted graph (`a = 1.0`), Leiden CPM emitted **135 dwarfs out of 153 raw clusters** at `c16` target 150 (collapsing `k` to 59) and **51 of 141** at `sub` target 150 (collapsing `k` to 98, built as `b98`), scattering merged dwarfs back across the map. Meanwhile Arm C (`e2c16-C-both`) intersected 15-NN vector and 30-NN map edges, shattering the 65K graph into 6,603 disconnected components (`resolution = 1e-8`, `k = 1,012`).

3. **Unmeasured global frame & `top-0.1%` trade-off.** `E1`/`E2` scored only `true-15` on `M1`'s UMAP-top map. A diagnostic running Arm D (mass-weighted 3D map k-means) directly on `2^18` (`c18-D-map-150`) **already passes the original E1 bar** (`fill = 4.90%`, `one-piece = 70/150 (46.7%)`, `home = 97.1%`, `true-15 = 88.27%`), but drops `top-0.1%` from `68.64%` (`today-145`) to `63.26%` (−5.38 pts) because flat Voronoi planes slice through density blobs on a UMAP top that is known (`Q25`/Lance) to trail a **32K small-network top** by 3.6–6.7 pts at 2K–10K neighbors.

**What the owner should be able to decide at the end.** Which map-aligned cut over `2^18` (or 302K Lance fine centroids) to adopt for the 3-level mobile/desktop world AND the flat ~2,049 web workhorse; whether cutting along 3D density valleys with semantic edge weights beats 3D Voronoi on shape, `true-15`, `top-0.1%`, and Haiku naming coherence; how much a better global top (`small-network` or `Q25`) recovers `top-0.1%` and reduces cross-subject joins; and whether spatially splitting `labels-l2` is worth keeping as a cheaper fallback.

---

## Diagnostic Baseline (Already Measured, 2026-11-22)

MONET 19.3M (`m/hunt-monet`, 19,334,153 rows, 4,096 queries), exact `regroup.py` `shape()` scorer:

| Cut | Nodes cut | k | `true-15` | `top-0.1%` | `home` | `fill` | `1-piece` | `wrap` | `32³` voxel purity (med cont/vox) | Size med [min–max] | Gini |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `today-145` | `q10` (indep.) | 145 | 89.65 | 68.64 | 67.25 | 2.23% | 2 (1.4%) | 4.22 | 79.4% (15) | 126K [36K–312K] | 0.28 |
| `e2-B-a1.00-150` (`b98`) | `sub` (indep.) | 98 | 89.47 | 68.01 | 75.86 | 2.50% | 2 (2.0%) | 4.09 | 82.1% (13) | 191K [42K–422K] | 0.29 |
| `e2c16-D-map-150` | `2^16` (indep.) | 150 | 86.46 | 60.84 | 81.55 | 2.97% | 2 (1.3%) | 3.37 | 80.9% (15) | 123K [8.6K–331K] | 0.23 |
| `c18-D-map-150` | `2^18` (aligned) | 150 | 88.27 | 63.26 | 97.10 | **4.90%** | **70 (46.7%)** | **3.09** | *(~93.5%, 1)* | 129K [5.3K–331K] | 0.30 |
| `pure-3D-voronoi-150` | raw `coords3d` | 150 | 88.38 | 63.49 | 96.84 | 4.69% | 63 (42.0%) | 3.09 | **93.5% (1)** | 125K [15.8K–352K] | 0.27 |
| `c18-D-map-300` | `2^18` (aligned) | 300 | 86.00 | 56.86 | 96.67 | 4.11% | 116 (38.7%) | 3.22 | — | 59K [2.8K–214K] | 0.30 |

---

## Frozen Inputs (Reuse Directly — Zero GPU, Zero Re-Scan)

All artifacts exist on disk in the exact same 19,334,153-row order (`m/hunt-monet/rows.npy`):

1. **Primary space (`M1` MONET 19.3M, UMAP-top chain):** `gsv:/data2/latent-basemap-research/ruler-20261109/m/hunt-monet/`
   - `map/coords3d.f32.npy` (19,334,153 × 3 in `[0, 1]^3`)
   - `top15-18.i32.npy` (col 0 = `A18`, each row's nearest `2^18` centroid; 262,144 centroids, 40 empty)
   - `levels/18/centroids.npy` (262,144 × 768 unit vectors)
   - `labels-l1.i32.npy` (145), `labels-l2.i32.npy` (2,049)
   - `queries-pos.npy` (4,096), `true-top.i32.npy` (4,096 × 19,334 exact top-0.1% truth; first 15 cols = `true-15`)
   - `rows.npy` (pool row indices for naming thumbnails)
2. **Global frame comparators (Experiment 3, already placed in identical row order, verified 2026-11-22):** `gsv:/data2/latent-basemap-research/lance-maps-20261119/`
   - Fine anchors (302,180 fine centroids): `p2/monet/ivfpq_e32k.umap-s0.s0/fine.f32.npy` and `N1x-near15.i32.npy` (col 0 = nearest fine centroid)
   - Three maps over those exact fine centroids (raw 3D coords — cubify each with `m1.py`'s `compute_frame` / `to_unit`, `0.1..99.9` percentile + 2% pad, before scoring `shape()`):
     - UMAP top control: `maps/monet/ivfpq_e32k.umap-s0.N1x/layer.f32.npy`
     - Small-network top (`net-c100`, 30 GPU-min): `maps/monet/ivfpq_e32k.net.N1x/layer.f32.npy`
     - Q25 fine-centroid network top: `maps/monet/ivfpq_e32k.q25.N1x/layer.f32.npy`
3. **Existing `E1`/`E2` baselines:** `gsv:/data2/hunt-lab/cluster/work/e/scores.json` and `today-145.npy`, `e2-B-a1.00-150.npy`.
4. **Naming pipeline:** `gsv:~/code/latent-hunt-lab-tiles/pipeline/naming/` (`sample.py`, `caption.py`, `name.py`, model `anthropic/claude-haiku-5.5` via OpenRouter, `MONET` adapter already working from `tiles-b98-l1`).

---

## Shared Scoring & Stage 0 Gate

Every cut across all 4 experiments is scored identically and saved to `gsv:/data2/hunt-lab/cluster/work/e3/scores.json` (with `.npy` label arrays beside it):

- **Neighbor containment (all 4,096 queries):**
  - `true-15`: share of exact 15 nearest neighbors in the query's own container.
  - `top-0.1%`: share of exact top-0.1% (19,334 neighbors; striding `[:, ::10]` gives 1,934 columns within 0.02 pts and runs in < 1s — verify full vs `::10` on `today-145` once and document).
- **Spatial shape & contiguity (all 19.3M rows on the arm's `[0, 1]^3` map):**
  - `home` (C8): share of images whose own container's coordinate-wise median is nearest on the map.
  - `fill` (median & p90), `one_piece` (count & %), `wrap` (median), `aspect` (median / p90) — exact `regroup.py` `shape()` (`g = 16`, `0.5..99.5`, 4% pad, `>= max(3, 0.05%)`, closing radius `g / 3`).
  - `voxel32_purity` & `voxel32_med_containers`: on a global `32³` grid over `[0, 1]^3` (1M uniform fixed sample, seed 42), mass-weighted dominant-container share per voxel and median number of containers present in voxels with ≥ 50 sampled points.
- **Size & balance:** `k`, `size_min`, `size_median`, `size_max`, `gini`.
- **Stability (winning arms only):** 2-seed ARI over rows (1M sample).

**Stage 0 Gate (mandatory before new arms):** Reproduce `today-145` (`true15 = 89.65`, `fill = 2.23%`, `home = 67.25`, `one_piece = 2`) and `c18-D-map-150` (`fill >= 4.5%`, `one_piece >= 40%`, `true15 >= 88.0`). Stop and diagnose if anything drifts.

---

## Experiment 1: Map-graph & semantic-weighted Leiden on `2^18` with map-aware balancing

**Goal.** Test whether cutting along **3D density valleys** on `2^18` (262,144 nodes, each with exact mass, unit centroid vector `V`, and mean 3D map position `pos`) beats `c18-D-map-150` (flat Voronoi planes) on `one-piece`, `fill`, `true-15`, and `top-0.1%`, while fixing `regroup.py`'s broken `balance()`.

### Fixes required before running
1. **Map-aware `balance_map(lab, w, pos, V, mode)`:**
   - **Dwarf merge (`size < 0.3 × mean`):** merge each dwarf into the surviving container with the **nearest 3D map center** (or highest shared 3D-kNN boundary weight among its 3D map neighbors — prefer boundary-connected neighbor first, nearest 3D center as fallback). Never merge across the map by cosine alone.
   - **Giant split (`size > 2.5 × median`):** split by mass-weighted **3D k-means on `pos`** (or inside-container 3D-skeleton Leiden) into `ceil(size / (1.5 × median))` parts. Never split by high-D vector k-means alone.
   - **Target `k` calibration:** calibrate the Leiden CPM resolution search against the **post-balance `k`** (not raw `k` before merging 100+ dwarfs!), requiring final `k` in `[135, 165]` for target 150 and `[270, 330]` for target 300.
2. **Runtime guard for 262K nodes (keep total Exp 1 under ~8 CPU core-hours):**
   - `leidenalg` on 65K nodes took ~45–60 min when searching 15–30 resolutions with `n_iterations=-1`. At 262K nodes a naive sweep would burn the CPU budget.
   - Use **two strategies**:
     - First build **fast micro-cells (`M8K` / `M16K`)**: mass-weighted 3D k-means on `2^18` `pos` to `8,192` (or `16,384`) ultra-tight 3D micro-regions (each ~2,300 images, ~32 `2^18` centroids, takes ~15s CPU). Confirm micro-cell spatial scatter is tiny (`p99 < 0.015`). Leiden over `8,192`–`16,384` nodes takes **seconds per resolution**, letting us sweep all arms, weights, and resolutions cleanly!
     - Then run **direct `2^18` Leiden** on the **top 2 winning recipes** from the micro-cell sweep (using `n_iterations=2` to bracket the resolution in 4–6 probes, then `n_iterations=-1` only at the final 1–2 resolutions) to verify whether direct 262K adds anything over 16K micro-cells.

### Arms (all at target `k ≈ 150`; run top 2 also at `k ≈ 300`)
| Arm | Graph / Method | What it tests |
| --- | --- | --- |
| `c18-D-map` | Mass-weighted 3D k-means on `2^18` `pos` (no balance, plus `c18-D-map-bal` with map-aware balance) | Convex Voronoi reference (already verified at 4.90% fill, 46.7% 1-piece) |
| `c18-L-map` | Leiden CPM on **3D spatial 15-NN graph** (`mapw = exp(-(d/σ)^2)`), map-aware balance | Pure density-valley cuts in 3D without flat Voronoi slicing |
| `c18-L-skel-cos` | **3D-skeleton + semantic weights:** edges = **3D spatial 15-NN graph only** (guarantees 3D contiguity; zero teleporting edges), edge weight = `max(cos, 0)^p * mapw^q` — sweep `(p, q) ∈ {(1, 0), (2, 0), (1, 1), (2, 1)}` | Cuts along **semantic boundaries** *within* 3D-contiguous regions: prevents merging two unrelated adjacent subjects across a sharp cosine drop while never teleporting across the map |
| `c18-L-blend` | Union of 3D 15-NN and vector 15-NN, weight `(1 - a) * cos_norm + a * mapw`, `a ∈ {0.75, 0.90}`, map-aware balance | Direct apples-to-apples fix of `E2` Arm B (same graph, aligned nodes + fixed balance) |
| `c18-ward-3d` *(optional, fast on `M8K`)* | 3D-connectivity-constrained Ward / average-linkage agglomerative clustering on `M8K` micro-cells using PCA-768 cosine distance (sklearn `AgglomerativeClustering(connectivity=A_map15, metric='cosine', linkage='average')` or Ward on unit `V`) | Strictly connected 3D regions merged purely by highest semantic similarity — zero CPM dwarf collapse, exact `k = 150` and `k = 300`! |

> **Note on `c18-ward-3d` (connectivity-constrained agglomerative on `M8K`):** On 8,192–16,384 tight 3D micro-cells, `sklearn.cluster.AgglomerativeClustering` with sparse 3D-kNN `connectivity` runs in ~15–60 seconds, guarantees **100% 3D graph-connected containers**, hits **exact `k = 150` / `300`**, and merges strictly by semantic similarity (cosine / Ward on PCA-768) — making it an ideal head-to-head test against Leiden CPM! Include it with map-aware balance (`c18-ward-3d-bal`) and unbalanced (`c18-ward-3d`) so we see raw size balance too.

---

## Experiment 2: Nested 2-level cut on `2^18` (150 → ~2,049) + Haiku naming read

**Goal.** Validate that the winning cut produces **both** clean top-level containers (~150, for mobile & desktop regions) **and** clean sub-containers (~2,049, for the flat web/desktop workhorse), and check whether semantic-weighted 3D cuts eliminate the ~1-in-15 "two unrelated subjects joined" failure seen in `b98`.

1. **Level-2 nested cut (~2,049 sub-containers):**
   - Take the top 2 Level-1 winners from Experiment 1 (e.g., best of `L-skel-cos` / `ward-3d` / `L-map`) plus `c18-D-map-150`.
   - Inside each Level-1 container `c`, cut its `2^18` centroids into `max(2, round(2049 * mass_c / N))` sub-containers using (a) inside-container `L-skel-cos` (or `ward-3d`) and (b) inside-container 3D k-means.
   - Score the resulting ~2,049 flat sub-containers on the **exact same scorer** alongside `today-l2` (`labels-l2.i32.npy`, 2,049 sub-containers: `true-15 = 79.4%`). Measure how much `fill`, `one-piece`, `home`, `wrap`, and `32³` purity improve for the **flat 2,049 world**.
   - Note that every `2^18` centroid already maps cleanly to `world-monet-v1-leaf18`'s leaves (and `leaf16`-sized ~210-image leaves can be formed by merging `2^18` centroids inside each sub-container without ever crossing sub-container boundaries).
2. **Semantic read via `pipeline/naming` (Haiku 5.5 on OpenRouter, ~$0.05 per 150 containers):**
   - Run `pipeline/naming` on **two** Level-1 cuts at `k ≈ 150`:
     1. The Experiment 1 overall winner (e.g. `c18-L-skel-cos` or `c18-ward-3d`)
     2. `c18-D-map-150` (pure 3D Voronoi control)
   - For each run, inspect the captions + `spread` notes + sub-container compositions (and spot-check the 15 lowest-cosine-cohesion containers) to count how many of ~150 containers read as **two unrelated subjects joined** (the same audit that found 6 of 98 = 6.1% in `b98`). Also report **mean intra-container cosine cohesion** (mean cosine of member vectors to container mean vector) for every cut in Exp 1 & 2, so we have a free quantitative proxy for semantic purity alongside the Haiku read.

---

## Experiment 3: Global frame comparison (UMAP top vs Small-Network top vs Q25 fine-network top)

**Goal.** Measure whether the `top-0.1%` gap (−5.4 pts for `c18-D-map-150` vs `today-145`) and any residual cross-subject joins come from `M1`'s **UMAP top** rather than from map-aligned cutting itself.

**Zero GPU, zero re-placement:** reuse the three existing `lance-maps-20261119` MONET 19.3M maps (`ivfpq_e32k.{umap-s0, net, q25}.N1x/layer.f32.npy`) over their shared 302,180 fine centroids (`N1x-near15.i32.npy[:, 0]`, `fine.f32.npy`).

1. **Prep & sanity check:**
   - Cubify each of the three `layer.f32.npy` files into `[0, 1]^3` using `m1.py`'s exact `compute_frame` (`0.1..99.9` percentile, 2% pad) + `to_unit`.
   - Confirm tight localization of `N1x-near15[:, 0]` on all three maps (`p99` distance image → fine-centroid mean, `% > 1 container spacing`).
2. **Apples-to-apples cut across all 3 frames (target `k ≈ 150`):**
   - Run `D-map-150` AND the Experiment 1 winning recipe (`L-skel-cos` / `ward-3d`) on all three frames (`umap-s0`, `net`, `q25`) using the exact same 302K fine centroids, queries, and truth.
   - Report one side-by-side table: `true-15`, `top-0.1%`, `home`, `fill`, `one-piece`, `wrap`, `32³` purity, `cosine cohesion`, `Gini`.
   - **Conditional naming check (~$0.05):** if `net` or `q25` lifts `top-0.1%` by **≥ +2.0 pts** over `umap-s0` at equal or better shape, run Haiku naming on that frame's ~150 winning containers and check whether cross-subject joins drop.

---

## Experiment 4: Spatial-split hybrid on existing `labels-l2` (reuse-focused control)

**Goal.** Test the cheapest possible path that stays closest to `world-monet-v1-leaf16` without re-cutting all 2,049 sub-containers from scratch: **split existing `labels-l2` sub-containers only where they are spatially disconnected**, then regroup into ~150 containers.

1. For each of the 2,049 existing sub-containers in `labels-l2`:
   - Assign its `2^18` centroids (intersect `(labels-l2, A18)` or assign each `2^18` centroid to its majority `labels-l2` — first check what % of images keep their `labels-l2` under `(labels-l2)` majority vote on `2^18`, vs intersecting `(labels-l2, A18)`).
   - Build the 3D spatial 15-NN graph (or `32³` voxel 26-connectivity) among that sub-container's pieces; find connected components.
   - Keep every component ≥ 2,000 images as its own spatially-clean sub-container; absorb smaller stray components into the spatially adjacent sub-container with highest 3D boundary contact (or nearest 3D center).
2. Report how many sub-containers exist after splitting (e.g., ~2,100–2,500), what % of images moved sub-containers, and the new Level-2 scores (`true-15`, `home`, `fill`, `1-piece`, `wrap`).
3. Regroup those spatially-clean sub-containers into ~150 containers using the Experiment 1 winning method and score Level 1 beside Experiments 1 & 2.

This cleanly answers: *do we get 90% of the `2^18` win by spatially repairing `labels-l2`, or is a clean `2^18` two-level cut strictly better?*

---

## Decision Lines & Stop Gate

**Target pass bar (Level 1, `k ∈ [135, 165]`):**
- **Shape:** `fill ≥ 4.5%` (≥ 2× today's 2.23%), `one-piece ≥ 50%` (beating `c18-D-map-150`'s 46.7%), `home ≥ 92%`, `wrap ≤ 3.2`, `32³` voxel purity ≥ 90%.
- **Neighbors:** `true-15 ≥ 88.0%` (within 1.65 pts of today's 89.65%), `top-0.1%` as close to `today-145` (68.64%) as possible (target ≥ 65% on `M1`, higher on `net`/`q25`).
- **Balance & Semantics:** `Gini ≤ 0.30`, `size_min ≥ 20,000`, and Haiku cross-subject joins ≤ `b98` (6%) — ideally ≤ 2–3%.

**Stop before world/tile rebuilds.** Run Experiments 1–4 + Haiku naming + diagnostics autonomously without stopping, then **stop for owner review** before running `monet_regroup_world.py` / `build_tiles.py` / rebuilding bundles. The owner will pick the final cut (and whether to rebuild on `M1` UMAP or `net-c100`) from the completed table, curve, and names.

---

## Ceilings, Code & Outputs

- **Ceilings:**
  - **GPU:** **0 hours** (do not acquire the GPU lease).
  - **CPU:** **30 core-hours** ceiling (expected ~6–12 core-hours using `M8K`/`M16K` micro-cells + bounded direct-`2^18` verification; cap workers at ≤ 12 threads, `OMP_NUM_THREADS=1` inside multiprocessing).
  - **Disk:** **5 GiB** peak new storage on `/data2` (206 GiB free at start; respect 150 GiB floor). Delete any temporary cubified float32 copies of the Lance maps after Experiment 3 finishes if needed (each is only 221 MB).
  - **Dollars:** **$0.30** OpenRouter ceiling (2–3 naming runs of ~150 containers at ~$0.05–$0.08 each, `anthropic/claude-haiku-5.5`).
- **Code:** `gsv:~/code/latent-hunt-lab-tiles/pipeline/cluster/regroup_c18.py` (on branch `tiles-20261122`, keeping `regroup.py` untouched for reproducibility) and `regroup_c18_curve.py`.
- **Outputs:** `gsv:/data2/hunt-lab/cluster/work/e3/` (`scores.json`, `<cut>.npy`, `nodes18.npz`, `micro8k.npz`, `e3-curve.png`) and naming runs under `gsv:/data2/hunt-lab/naming/e3-*/`.
- **Report:** `latent-labs/research/campaigns/hunt-tiles-20261122/e3-c18-cuts.md` (with `e3-curve.png` plotting `true-15` AND `top-0.1%` vs `fill` / `one-piece`), plus dated summary entries in `logs/process/2026-11-11_latent-hunt-lab.md` and `logs/topics/basemap.md`.

## Report Deliverables

1. **Master comparison table (Exp 1 + Exp 4 + E1/E2 baselines):** every arm with `k`, `true-15`, `top-0.1%`, `cohesion`, `home`, `fill`, `one-piece`, `wrap`, `32³` purity (med cont/vox), `size_min/med/max`, `Gini`, 2-seed ARI (winners), and wall time.
2. **Trade-off plots (`e3-curve.png`):** `true-15` vs `fill` AND `top-0.1%` vs `one-piece`, showing `today-145`, `b98`, `E2` `c16`, and the new `2^18` frontier on the same axes.
3. **Level-2 (~2,049) table (Exp 2 + Exp 4 vs `today-l2`):** showing how much the flat web/desktop world improves when sub-containers are also cut over `2^18` (vs spatially-repaired `labels-l2`).
4. **Global frame table (Exp 3):** `umap-s0` vs `net-c100` vs `q25` on identical 302K fine centroids.
5. **Naming audit (Exp 2 & Exp 3):** side-by-side count and list of any cross-subject joins for the Experiment 1 winner, `c18-D-map-150`, and (if triggered) the best non-UMAP frame, compared directly against `b98`'s 6/98.
6. **Clear recommendation for the owner:** which Level-1/Level-2 cut (and which top frame) to build into the next MONET world + tileset, and exact estimated rebuild time/disk.
