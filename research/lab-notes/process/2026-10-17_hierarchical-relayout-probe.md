# Hierarchical relayout probe — October 17, 2026

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hier-relayout-20261017/` (scripts, results JSON, coordinates)
**Status:** owner-requested exploratory side probe; CPU only (8 threads), run alongside the OpenAlex fidelity campaign without touching its queue, files or sealed test rows. Not audited under campaign protocol.

## Question

Our maps recover regions well (B2000 ≈ 67%) but exact neighbors poorly (B15 ≈ 6% in 2D). Can we keep the native map's macro layout and re-layout only local windows, so tight recall improves while global movement stays bounded?

## Reasoning

- If every point moves at most ε, every pairwise map distance changes at most 2ε, so map neighborhoods at radii ≫ ε are essentially unchanged. With ε below the 2000-neighbor radius r2000, B2000-scale structure is kept and everything finer is free.
- Rank metrics are invariant to rotation, scale and translation inside a window. Any local layout can be shrunk and rotated into the window's footprint. A weighted similarity Procrustes picks the least-movement fit; the residual is only genuine reshaping.
- t-SNE attraction is kNN-local, so a 6000-point map window holding most true neighbors of its interior points gives nearly the same local affinities as a global fit. Missing outside repulsion causes boundary artifacts, so seams are the expected failure.
- Ceiling: true neighbors outside the window cannot be reached without moving more than the window radius, so B15 ≲ native B_M (≈ 70%), well above what t-SNE achieves.

## Method

OpenAlex validation panel: 250K references + 5K validation queries (store rows 0–255K; sealed test rows 255K+ untouched). Base map is native 2D at 200K cosine-LR updates; the scorer reproduces logged 6.396 / 41.573 / 67.357. Fit k-means (K=128) on map coordinates. Each window is the 6000 map-nearest points to a center. Local openTSNE (p30, cosine, exact kNN, initialized from the native window coordinates) is aligned to the native window by weighted similarity Procrustes (Gaussian weight on distance to center). Two stitches were tested: **hard** (each point takes its nearest-center window) and **blend** (weighted average across windows). The relayout is transductive: queries are embedded with everything else, which suits a static map of known points.

## Results (2D, single seed, validation panel)

| layout | B15 | B250 | B2000 | median move / r2000 | moved > r2000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| native 2D 200K | 6.40 | 41.57 | 67.36 | 0 | 0 |
| tiled relayout, hard | **25.41** | 47.02 | 63.39 | 0.50 | 7.2% |
| tiled relayout, blend | 13.14 | 41.12 | 65.79 | 0.41 | 6.1% |
| global t-SNE, same 255K points | 25.08 | 53.52 | 67.49 | (new layout) | — |

- Hard tiling reaches global-t-SNE tight recall while keeping the native macro layout: median movement is 0.55% of map diameter and p99 is 4.1%. Seams cost about 4 points at B2000.
- Blending fails: averaging two slightly different local layouts blurs the fine structure.
- Separate finding: transductive global t-SNE on the panel beats native at every budget, including B2000. The earlier "t-SNE loses wide recovery" result came from the anchor-fit + placement pipeline, not from t-SNE itself.
- Cost: 1728 s wall / 86 CPU-min for 128 windows (embarrassingly parallel); global t-SNE took 162 s.

## Round 2: UMAP 0.6dev tiles, mechanism controls, seam solutions (October 17, 15:00–17:40 UTC)

UMAP 0.6.0 (`gsv:/data/latent-basemap/umap06dev-env`; defaults init='recursive', optimizer='adam') with n_neighbors=15, cosine, and windows initialized from native. Each window takes 1.1 s (t-SNE: 17 s), so the full 128-window tiling takes 179 s on 8 threads. Seam queries are the 11% with d1/d2 > 0.8 to window centers. They are harder even on native (B2000 58.8 against 68.4 interior), so seam cost is measured against 58.8.

| layout | B15 | B250 | B2000 | seam B15 | seam B2000 | median move / r2000 | moved > r2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native 2D | 6.40 | 41.57 | 67.36 | 5.5 | 58.8 | 0 | 0 |
| tiled UMAP, procrustes hard | 17.33 | 50.57 | 66.35 | 14.1 | 54.4 | 0.33 | 5.2% |
| tiled UMAP, procrustes blend | 13.67 | 48.07 | 67.73 | 11.0 | 58.9 | 0.27 | 3.5% |
| tiled UMAP, joint sync λ=0.1, hard | 17.17 | 51.15 | 66.81 | 13.8 | 56.3 | 0.64 | 24.0% |
| tiled UMAP, halo warp (best) | ≈11.8 | — | ≈64 | — | — | — | 36–40% |
| tiled UMAP + seam pass M4000 band 0.7 | 16.43 | 48.31 | 66.83 | 15.0 | 57.1 | 0.33 | 4.9% |
| tiled UMAP + seam pass M4000 band 0.5 | 16.61 | 49.10 | 66.78 | 12.9 | 56.9 | 0.33 | 4.7% |
| tiled UMAP + global polish 30 / 100 ep | 4.03 / 6.12 | 32.7 / 38.1 | 67.0 / 69.3 | — | — | 0.98 / 1.35 | 49% / 65% |
| tiled t-SNE, procrustes hard (re-stitched) | 25.37 | 47.06 | 63.85 | 18.5 | 45.6 | 0.53 | 11.4% |
| tiled t-SNE, sync λ=1.0, hard | 25.28 | 47.03 | 64.05 | 18.3 | 46.8 | 0.59 | 18.9% |

Global UMAP controls (255K points, no tiling):

| arm | B15 | B250 | B2000 |
| --- | ---: | ---: | ---: |
| default, free init / native init | 6.21 / 5.78 | 38.67 / 37.90 | 69.22 / 70.01 |
| 500 epochs | 5.84 | 38.25 | 69.47 |
| local negatives, range 6000 / +exclude graph / range 2000 +exclude | 5.53 / 5.62 / 4.90 | 34.5 / 34.7 / 31.3 | 66.0 / 66.2 / 64.0 |
| local negatives 6000 +exclude, native init / 500 ep | 4.86 / 3.65 | 32.6 / 27.6 | 65.8 / 62.6 |
| min_dist 0 / +nn30 | 8.00 / 6.26 | 42.17 / 38.62 | 69.00 / 68.75 |
| Cauchy a=b=1 / repulsion 2 | 4.34 / 6.48 | 33.37 / 40.95 | 67.75 / 69.83 |
| heavy tail a=1, b=0.7 | 10.59 | 45.55 | 69.10 |

- Tiling, not the optimizer, produces the gain. Local negatives, extra epochs and native init all leave global UMAP at about 6% B15 or lower, and global polish erases a tiled layout's gain within 30 epochs. The working explanation is scale separation: each window is laid out at full resolution, then shrunk into its footprint, which makes min_dist and the kernel scale local. The kernel arms that help (min_dist 0, heavy tail) point the same way.
- Seams:
  - The seam-centred second pass is the only fix that clearly works. It cuts the seam cost from −4.4 to −1.7 B2000 points for about 1 point of B15.
  - Rigid sync, blending, the warp and global polish do not.
  - t-SNE tiles keep a −13-point seam cost even with sync.
- Seam-pass cost: about 3200 s, because the 373 init-from-stitched UMAP runs are slower than first-pass windows. Worth optimizing before scaling.

## Round 3: does a better global base raise the tiling ceiling? (October 17, 20:15 UTC)

Window ceiling is the share of a query's true top-15 mass that lies inside its hard-assigned window (K=128 k-means on that base, M=6000). It bounds tiled B15 on that base.

| base layout | window ceiling | B15 | B2000 | B6000 |
| --- | ---: | ---: | ---: | ---: |
| native 2D | 74.2 | 6.40 | 67.36 | 75.4 |
| global UMAP, native init | **78.4** | 5.78 | 70.01 | **80.7** |
| global UMAP, free | 77.0 | 6.21 | 69.22 | 79.1 |
| global UMAP, Cauchy rep2 | 76.7 | 6.48 | 69.83 | 78.6 |
| global UMAP, heavy a1 b0.7 | 75.7 | 10.59 | 69.10 | 77.1 |
| global UMAP, min_dist 0 | 75.6 | 8.00 | 69.00 | 77.4 |
| global t-SNE | 74.1 | 25.08 | 67.49 | 74.9 |
| global UMAP nn100 md0.5 ("coarse objective") | 74.5 | 1.56 | 57.68 | 79.4 |
| global UMAP nn200 md0.8 | 70.2 | 0.97 | 50.67 | 76.2 |

- Tiled UMAP on native reaches 17.3 against a 74.2 ceiling, so within-window layout quality is the binding constraint, not the base.
- The base matters only by about ±4 ceiling points. There is little local-vs-global trade-off at this scale: t-SNE, the best local layout, has the same ceiling as native.
- Naively coarsening the objective (large n_neighbors, large min_dist) raises B6000 but lowers the hard-window ceiling. Fixed k-means windows cut more neighborhoods once density is flattened. Optimizing the base requires optimizing for the window scheme actually used.

## Round 4: improving the window layouts on CPU (October 17, 20:30–22:40 UTC)

**Harness.** `wsweep.py` fits every 4th native window (32 windows, about 1275 owned validation queries), with one single-threaded process per window and 16 in parallel. It scores B15 inside the owner window's local layout. With hard stitching and similarity invariance, this tracks interior stitched B15: the proxy gave 19.0 / 27.8 where full stitching gave interior 17.7 / 26.2. A config takes about 35 s, against 3–40 min for a full stitch. Env: `gsv:/data/latent-basemap/sandbox/hier-relayout-20261017/env`, with umap 0.6.0 copied from umap06dev-env plus openTSNE 1.0.4 and PaCMAP 0.9.1.

Screen, 2D, M=6000 (local B15 / B50):

| family | best configs | notes |
| --- | --- | --- |
| UMAP 0.6dev | **nsr60 25.2 / 36.2**; nsr30+heavy07+nn10 24.4; nsr30 23.9; nsr15 21.8; heavy07 19.7; md0 18.1; base 16.7 | Negative-sample rate is the lever and saturates around 60. Heavier tails help only at low nsr. b=0.5, nn30 and repulsion 0.5 hurt. More epochs and local_connectivity do nothing. |
| t-SNE | dof0.7 **26.8**; dof0.5 26.4; base 26.3; p50 26.0; p10 25.5; exaggeration 2 14.0 | Plateau around 26–27. |
| t-SNE on uniform top-k affinities | k10 26.7; k15 25.4; k30 20.2 | Targeting top-k directly matches t-SNE but does not beat it. |
| PaCMAP | 12.2 | Fast (1.3 s per window) but low. |
| triplet refinement of t-SNE windows | at most +0.6 at best settings; long runs degrade | Hinge pulls near-miss true neighbors inside impostors. |

- **Window size** (K scaled to keep coverage): t-SNE scores 26.1 / 26.1 / 26.3 / 27.4 at M = 1500 / 3000 / 6000 / 12000. Tuned UMAP stays flat at about 24.3. Default UMAP falls 21.7 → 19.7 → 16.7 → 14.7 as windows grow, which fits the resolution explanation.
- **3D windows** (on native 3D windows; native 3D B15 is 10.2): uniform top-15 t-SNE 32.0, t-SNE 31.1, UMAP nsr60 29.0, UMAP base 22.5.
- **Interpretation.** 2D tops out at about 27% B15 and 3D at about 32%, across every objective tried. Global t-SNE over all 255K points sits at the same level. The binding constraint is embedding dimension, not window size, the base map or the optimizer.

Full 128-window confirmations (`stitch.py`):

| layout | B15 | B250 | B2000 | seam B15 | seam B2000 | median move / r2000 | moved > r2000 | window fit wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native 2D | 6.40 | 41.57 | 67.36 | 5.5 | 58.8 | 0 | 0 | — |
| tiled UMAP default, hard (round 2) | 17.33 | 50.57 | 66.35 | 14.1 | 54.4 | 0.33 | 5.2% | 179 s |
| **tiled UMAP nsr60, hard** | **24.76** | 47.87 | 66.48 | 17.9 | 56.1 | 0.34 | 4.0% | 277 s (16 procs) |
| tiled UMAP nsr60, sync λ=1, hard | 24.71 | 48.54 | 66.65 | 18.0 | 57.4 | 0.39 | 7.7% | — |
| tiled UMAP nsr60 + seam pass (M4000, band 0.7, nsr60) | 23.27 | 47.93 | 66.81 | 15.9 | **58.1** | 0.34 | 4.3% | +661 s |
| tiled t-SNE dof0.7, hard | 25.81 | 47.19 | 63.97 | — | 47.0 | 0.53 | 12% | 616 s |

- UMAP with 60 negatives per edge closes nearly all of the gap to tiled t-SNE (24.8 vs 25.8 B15) and keeps 2.5 more points of B2000 and much better seams. It is the recommended window engine.
- With the seam pass, the seam B2000 cost relative to native falls to −0.7 points, at a cost of 1.5 points of B15. The parallelized seam pass now takes 11 min instead of 53.
- Gotcha: forking a multiprocessing pool after sklearn's OpenMP neighbor search kills every worker ("fork() called from a process already using GNU OpenMP"), and `Pool.map` then hangs. `seam_pass.py` now uses spawned workers that load their inputs from an npz.

## Open

Moved to the research direction [plan-hierarchical-relayout.md](../../guides/plan-hierarchical-relayout.md):

- full-density windows on the training anchors
- the seam ladder (fixed halo, soft HSNE-style windows, two-level tiles)
- tile kernels and size
- routing for new points
- 3D, seeds and a fresh panel

## October 18 update after the OpenAlex campaign

The owner authorized a new 12-hour OpenAlex/MONET campaign, ending October 18
12:37:12 UTC (8:37 a.m. EDT). The [revised plan](../../guides/plan-hierarchical-relayout.md)
uses the replicated conditional-placement map as the OpenAlex incumbent and
records the completed campaign's negative full-anchor window result. The panel
numbers above remain transductive and exploratory. The observed 27%/32%
plateaus are not a demonstrated dimensional limit, and window containment is
a bound for window-restricted retrieval rather than all globally scored stitched
maps. [New campaign record](2026-10-18_hierarchy-campaign.md).
