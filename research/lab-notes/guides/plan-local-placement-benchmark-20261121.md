# Plan: local placement benchmark (`micro_source10` vs fast alternatives)

Written 2026-11-21. For an executing agent. Runs on CPU only (0 GPU hours) beside ongoing campaigns without touching the GPU lease.

**Why.** `micro_source10` (anchored 15-centroid dual Gram ridge regression + smooth `0.45 × gap` ball squash, inherited from October's OpenAlex Round 15–20) has been frozen across the entire November centroid-chain campaign. Past experiments proved three things:
1. T3 (`basemap-ruler-20261109/t3-learning.md`) showed `K=15` is saturated, `rfrac=0.45` is a solid knee, moving the center away from anchor `#1` destroys local recall (−13 to −38 pp Top 0.1%), and broad recall (`R1%`) is set by centroid positions rather than the micro-chart.
2. T4 (`t4-learning.md`) showed `micro_source10` beats neighbor-mean placement on refined interiors, **but** leaves 31–61% of points in dense leaves (`> 300`) when centroids are uneven.
3. L2 (`l2-learning.md`) showed October's slow iterative **eight-start race** (`0.09 CPU-s/point`, 50–100 CPU-h per 4M cell) beats `micro_source10` by **+4.3 pp B15** (`23.4%` vs `19.1%`) and **+4.1 pp Top 0.1%** (`90.9%` vs `86.8%`) on OpenAlex 4M.

What we have **never** tested systematically on the 3D three-space ruler is whether a **different fast local placement rule**—still zero-GPU, `< 0.5 ms/query` on a client, and cheap offline—can capture part of that `+4 pp B15` upside or substantially reduce T4 clumpiness.

**What the owner should be able to say at the end.** Whether `micro_source10` should remain our frozen local placer or be replaced by a strictly better fast rule (for offline builds, client lookup, or both); how much of the `+4.3 pp B15` iterative gap is reachable in 5–15 cheap 15-anchor steps; and whether directional Voronoi cell bounds fix clumpiness without hurting `B15` or `Top 0.1%`.

---

## Frozen Inputs (Reuse Directly — Zero Re-Scan, Zero GPU)

Reuse T3's exact saved 4M assets across all three spaces (`experiments/ruler_20261109/t3.py`):
- **Spaces (4M references, 4,096 development queries; no sealed set opened):**
  - `openalex`: D1 262k e-means centroids at net3 positions, L0 instrument (+ topic-vote retention).
  - `monet`: E3 262k e-means centroids at e3-net3 positions, R1 instrument.
  - `minilm`: F5 262k e-means centroids at F5-network positions, F5 instrument.
- **Exact anchor IDs already on disk:** `/data2/latent-basemap-research/ruler-20261109/g/t3/{openalex,monet,minilm}/top50-exact-reference.npy` (first 15 columns) and `d50` reranked top-15 queries via `t3.space(ds)`.
- **Stage 0 Gate (mandatory before any new arm):** Reproduce T3's `base` (`micro_source10`) scores on all three spaces within `0.05 pp` (`OpenAlex: Top 0.1% 85.2, B15 14.0, R1% 76.7`; `MONET: 93.4 / 17.5 / 89.6`; `MiniLM: 77.7 / 10.1 / 70.9`). Stop and diagnose if reproduction drifts.

---

## Stage 1 Arms (12 Fast Local Placers, All Using the Exact Same 15 Anchors)

Every arm receives the exact same inputs per point: query unit vector $x \in \mathbb{R}^d$, its 15 nearest anchor vectors $D \in \mathbb{R}^{15 \times d}$ (ordered by cosine similarity $s_0 \ge \dots \ge s_{14}$), and their 3D map coordinates $W \in \mathbb{R}^{15 \times 3}$.

### Baselines
| Arm | Rule | Role |
| --- | --- | --- |
| `ms10` | Current `micro_source10` (`K=15`, `ridge=0.10`, weights `1/(r+1)`, isotropic `0.45 × min_gap`, smooth squash) | Frozen control (T3 `base`) |
| `snap1` | Place at `W[0]` (nearest centroid only) | Lower-bound bead control |
| `bary-sim` | Softmax cosine-weighted barycenter $\sum_i \text{softmax}(s_i / \tau) W_i$ (`τ` fixed at `0.05`, no query tuning) | Classical weighted-average control |

### Family A — Weighting & Regularization (Isolated 1-Knob Changes on `ms10`)
| Arm | Rule | Hypothesis tested |
| --- | --- | --- |
| `ms-r01` | `ms10` with `ridge_fraction = 0.01` | Was `0.10` over-damping 3D tangents on MONET/MiniLM? |
| `ms-r03` | `ms10` with `ridge_fraction = 0.03` | Intermediate ridge sweep |
| `ms-r30` | `ms10` with `ridge_fraction = 0.30` | Does stronger damping reduce noisy anchor overshoot? |
| `ms-simw` | Replace fixed rank weights `1/(r+1)` with similarity weights $w_i \propto \exp((s_i - s_0) / \tau)$, $\tau = 0.05$ | Rank weights ignore whether `#2` has cosine `0.95` vs `0.30` |
| `ms-lle` | Classic LLE affine weights: solve $(G + 10^{-3}\text{tr}(G)I) w = \mathbf{1}$, normalize $\sum w_i = 1$, form offset $d = \sum_{i>0} w_i (W_i - W_0)$, pass through the same smooth `0.45 × gap` squash | Standard textbook local linear reconstruction vs dual ridge |

### Family B — Cell Geometry & Anti-Clumping (Testing T4's Clumpiness Bottleneck)
| Arm | Rule | Hypothesis tested |
| --- | --- | --- |
| `ms-voronoi` | Same tangent direction $\hat{u}$ as `ms10`, but replace isotropic `0.45 × min_gap` with **directional Voronoi bound**: along $\hat{u}$, compute distance to the nearest perpendicular bisector among the 14 anchor neighbors, $r_{\text{vor}}(\hat{u}) = 0.90 \cdot \min_{j > 0,\; (W_j - W_0)\cdot \hat{u} > 0} \frac{\|W_j - W_0\|^2}{2 (W_j - W_0)\cdot \hat{u}}$, capped at `1.5 × median_gap(W_0, 15)` (so boundary points never fly off) | Isotropic `min_gap` shrinks the entire ball down to the single tightest sibling even when other directions are open |
| `ms-aniso` | Replace scalar `scale2` with per-axis / directional variance along $\hat{u}$ from the 15 local map offsets, keeping the `0.45 × gap` outer bound | Matches local map anisotropy (stretched ridges/sheets) |

### Family C — Fast 15-Anchor Local Iterative Refinement (Middle Ground to L2's `+4.3 pp` Race)
| Arm | Rule | Hypothesis tested |
| --- | --- | --- |
| `opt-stress5` | Start at `ms10` position; run **5 steps** of damped Newton / SMACOF stress minimization matching 3D distances $\|y - W_i\|$ to locally scaled high-D distances $\alpha \sqrt{2(1 - s_i)}$ (weighted by `1/(r+1)`, where $\alpha$ matches median anchor-to-`#1` map/source distance ratio), projected into anchor `#1`'s Voronoi cell (or `0.45 × gap` ball) | Can 5 cheap microsecond steps capture L2's `+4.3 pp B15` iterative gain? |
| `opt-stress15` | Same as `opt-stress5` with **15 steps** | Checks convergence vs cost curve of local stress |
| `opt-umap10` | Start at `ms10` position; run **10 steps** of UMAP-style local cross-entropy attraction ($p_i = \exp(-(d_i - d_0)/\sigma_i)$ calibrated to `log2(15)`) against the 15 anchors (with gentle repulsion to lower-ranked anchors), bounded by `ms-voronoi` | Does a UMAP-native local loss match a UMAP/MLP map better than Euclidean stress? |

*Optional combination arm (only if two distinct families both win cleanly in Stage 1):* combine the best weighting/geometry win with the best iterative win (`best-combo`), clearly marked exploratory.

---

## Qualification & Invariance Checks (Run on Synthetic + 1,000 Real Fixtures Before 4M Runs)

Every new placer must pass a fast unit suite before running 4M placements:
1. **Batch vs single-query identity:** placing 1 query alone matches placing it inside a 2,048-row batch (`max abs diff < 1e-5`).
2. **Degenerate fixtures:** zero displacement (`x == D[0]`), duplicate anchors, collinear anchors, and tiny/zero neighbor gaps produce finite coordinates (`0` NaN/Inf).
3. **Strict cell boundedness:** no point escapes its declared cell bound (`0.45 × gap` or `0.90 ×` Voronoi cap).
4. **Speed check:** single-threaded client latency on 1,000 queries is measured first; if any arm exceeds **2.0 ms/query** single-threaded (which would mean > 2 CPU-hours per 4M run), optimize or vectorize before launching 4M.

---

## Measures (All 4,096 Dev Queries, Paired 95% Bootstrap CIs)

For every arm × space (`openalex`, `monet`, `minilm`):
1. **Local & global quality (all 4,096 dev queries, paired against `ms10`):**
   - Five-depth **wider score** (`15 / 100 / 400 / 2,000 / 10,000`)
   - **`Top 0.1%`**, **`B15`**, **`B2000`**, **`R0.1%`**, **`R1%`**
   - **OpenAlex 15-NN topic-vote retention**
   - Save per-query `.npz` arrays and report **mean delta vs `ms10` + paired 95% bootstrap CI** (1,000 resamples) so small differences aren't misread as noise.
2. **Evenness / clumpiness (Q7 leaf rule on full 4M map):**
   - `% of rows in leaves > 300`, `largest leaf`, `median leaf`, leaf Gini.
3. **Placement cost:**
   - **Offline throughput:** wall seconds & CPU core-seconds for 4M placements on 10 CPU threads.
   - **Client latency:** single-threaded p50 and p95 latency in **ms/query** over 4,096 queries (the zero-GPU client path).

---

## Stage 2 — Promotion Validation (Run Only If an Arm Clears the Bar)

**Promotion bar from Stage 1:** An arm advances to Stage 2 only if, across **at least 2 of 3 spaces** (and with no statistically significant regression `> 0.3 pp` on `Top 0.1%`, `R1%`, or OpenAlex topic retention on any space):
- **Accuracy win:** `B15` improves by **≥ +1.5 pp** (paired 95% CI strictly above 0), **OR**
- **Evenness win:** `leaves > 300` drops by **≥ 10 pp** with neutral-or-better `B15` and `Top 0.1%`,
- **AND cost holds:** single-threaded client latency **≤ 0.5 ms/query** (p95) and offline 4M placement **≤ 3× `ms10` CPU**.

If any arm clears the Stage 1 bar, run two targeted checks:
1. **Multi-level chain check (`working-chain` on MiniLM & MONET):** Test whether using the winning placer *also* for chaining `260k` against `32k` and `1M/2M` against `260k` (not just row placement!) compounds gains or causes drift down the chain.
2. **Refined container check (T4's 20 OpenAlex + 20 MONET containers):** Measure whether the winning placer narrows the gap between client-only centroid interiors (`a-base`, 31–35% in `leaves > 300`) and server-backed member interiors (`c-ms10`, 7–12%).

If **no** arm clears the Stage 1 bar, stop after Stage 1 and record that `micro_source10` remains the validated default.

---

## Limits & Outputs

- **Ceilings:** **0 GPU-stage hours**; **25 CPU core-hours** total (~12 core-h for Stage 1 across 12 arms × 3 spaces; up to 13 core-h reserved for Stage 2 only if promoted); **15 GiB** peak new disk on `/data2` (keep > 200 GiB free on `/data2`). Delete temporary 4M `{reference,query}.npy` arrays immediately after each arm is scored; retain `per-query/*.npz`, `occupancy.json`, timing records, and summary JSON/tables.
- **CPU politeness:** Cap worker processes (`<= 10` threads, single-threaded BLAS inside workers via `threadpoolctl`) and yield to Q25 / centroid-trainer timed queues if both share `gsv`.
- **Code:** `gsv:~/code/latent-basemap/experiments/local_placement_20261121/`.
- **Outputs:** `gsv:/data2/latent-basemap-research/local-placement-20261121/`.
- **Report:** `latent-labs/research/campaigns/basemap-ruler-20261109/t6-local-placement-learning.md`.

## Report Deliverables

1. One paired summary table per space (`openalex`, `monet`, `minilm`): `B15` (delta + 95% CI), `Top 0.1%`, wider `15 / 100 / 400 / 2k / 10k`, `R1%`, topic retention (OpenAlex), `leaves > 300`, offline CPU-s, and client p50/p95 `ms/query`.
2. Direct comparison against L2's `+4.3 pp B15` eight-start race reference: how much of that gap do 5–15 steps of 15-anchor local optimization actually recover, and at what latency?
3. Clear yes/no recommendation for the owner: **keep `micro_source10` frozen**, or **promote winner** (with exact client & chain migration notes).
