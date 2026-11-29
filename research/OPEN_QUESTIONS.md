# Open Questions & Future Directions

This document collects open research and engineering questions left after publishing the canonical
chained 3D basemap recipe ([`basemap/recipe/`](../basemap/recipe/)). Every item below starts from
measured numbers in [`research/lab-notes/`](lab-notes/README.md) rather than speculation, and
sketches what a concrete next experiment would test.

---

## 1. Chained `nested-4m` centroids (`c99-18-15`) + local surgery

**Background.** In Part I ([`i2-learning.md`](lab-notes/campaigns/basemap-ruler-20261109/i2-learning.md))
we tested `nested-22` / `nested8`: 4.16M child centroids (`min(16, rows // 10)` per parent) fitted
inside `2^18` (262K) parent centroids on MiniLM 84.7M ([`h3.py`](campaigns/2026-11_recipe/ruler_20261109/h3.py)).
Under Part I's **pre-chaining** flat network layout, `nested8` missed flat `2^22` on B15 by `1.27`
points (`10.04` vs `11.31`), which triggered the preset gate that cancelled Q16 (building nested
children on MONET).

One day later, Part J ([`j1-learning.md`](lab-notes/campaigns/basemap-ruler-20261109/j1-learning.md),
[`g10-report.md`](lab-notes/campaigns/basemap-ruler-20261109/g10-report.md)) chained those same 4.16M
nested children on top of `18-15` (`c99-18-15`). Chaining erased the −3.2 top-0.1% gap and made
`c99-18-15` the strongest MiniLM map in Part J across `100..10,000` neighbors while cutting the
static client placement index by ~8×:

| MiniLM 84.7M map | 15 | 100 | 400 | 2,000 | 10,000 | B15 | R0.1% | R1% | Client file | Per-query fetch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c21-18-15` (adopted) | **97.5** | 88.9 | 76.6 | 57.6 | 33.6 | **10.0** | 64.0 | 75.4 | 92.7 MB | 38.4 KB (1 hop) |
| **`c99-18-15` (nested 4.16M)** | 97.2 | **92.1** | **83.7** | **62.7** | **35.9** | 9.9 | **64.8** | **76.5** | **11.9 MB** | ~137 KB (2 hops) |

Because MONET never had a nested child table and `c21-18-15` / `c20-18-15` required zero rework to
adopt in Part K ([`k1-learning.md`](lab-notes/campaigns/basemap-ruler-20261109/k1-learning.md)),
chained `nested-4m` was never pushed further.

**What to test next:**
- **Validate on MONET (and OpenAlex/Jina):** build `c99-18-15` (or nested children under `2^18` /
  `2^20` parents) on MONET 19.3M and 103.6M to measure whether the mid-range gain transfers to image
  embeddings (where `c20-18-15` already scores `99.5 / 98.1 / 93.5 / 84.9`) and confirm client index
  shrinkage (`80.5 MB` → `~18–20 MB` for `pq64` at `2^18`).
- **Adapt local surgery ([`basemap/recipe/update.py`](../basemap/recipe/update.py)):** keep parent
  (`2^18`) and child (`~4M`) tables + CSR `offsets` strictly append-only; use parent-gated top-8
  search during the novelty scan and row placement; fit new parents `C_np` chained under `C_nc`
  (reusing Round 6 outskirts unchanged) and spawn `min(16, rows // 10)` children per new parent
  (largely superseding C3 `top_up`); re-verify `fit_all_margin` at finer child density (~20
  rows/child vs ~74 rows/centroid at `2^18`).
- **Two-hop latency vs. download tradeoff:** measure real browser/edge lookup latency for the
  two-stage HTTP range fetch (`50` parent vectors → `~127` child vectors + positions) vs. keeping
  child codes PQ-compressed (`~5.6 KB` vs `~99 KB` float16).

---

## 2. Billion-scale (1B+) basemaps (e.g., LAION-2B / 1B+ image or text collections)

**Background.** The largest builds measured so far are **103.6M MONET** (`c20-18-15`, 99
rows/centroid, [`n1-monet-104m-learning.md`](lab-notes/campaigns/basemap-ruler-20261109/n1-monet-104m-learning.md))
and **343.1M MiniLM** (`c21-18-15`, 164 rows/centroid, G4 in
[`g10-report.md`](lab-notes/campaigns/basemap-ruler-20261109/g10-report.md)). At 343M rows, the
`2^21` table held top-0.1% at `95.1` (`−2.4`), but `B15` fell from `10.0 → 4.9` because 164 rows per
centroid is well past the B15 peak (~30–60 rows/centroid).

Scaling to **1B–2B rows** (such as LAION-2B CLIP/SigLIP/DINO embeddings, which was never run in Part
L — see [`g11-report.md`](lab-notes/campaigns/basemap-ruler-20261109/g11-report.md)) hits three new
regimes at once:
1. **Finest centroid grain (~`2^23`–`2^24`, 8M–16M centroids):** flat GPU e-means already OOMed at
   `2^22` on a 32 GB GPU in Part I (`i2-learning.md`) and had to be fitted in parts (`1,024` coarse
   cells → per-cell e-means). At 1B+ rows, **nested / hierarchical centroids** (Question 1 above:
   e.g. `2^15 → 2^18 → 2^20` chained parents with `~16` children per `2^20` parent = ~16M leaves, or
   partitioned e-means) become mandatory both for fitting and for avoiding an exhaustive `1B × 16M`
   top-15 search pass.
2. **Exact truth & scoring at 1B+:** scoring `top-0.1%` at 1B rows means finding the top `1,000,000`
   true neighbors per query and querying `10,000`–`100,000` 3D map neighbors across a 12+ GB
   coordinate array; exact GPU streaming search + disk-backed sharded truth is needed.
3. **Interactive world hierarchy & serving:** at 104M MONET, 146 containers / 2,078 sub-containers
   already put ~690K images per container and ~50K per sub-container. At 1B+, a 3-level container
   hierarchy (or ~10,000–20,000 rooms) and sub-1 GB range-friendly static bundle shards are needed so
   navigation and room downloads stay bounded.

**What to test next:**
- Build a 1B+ LAION (or 1B+ open web text/image) chained map using a nested finest tier (`2^15 →
  2^18 → 2^20` + ~16 children/parent ≈ `16.8M` leaves, ~60–120 rows/leaf).
- Measure end-to-end build wall time, storage footprint, wider score (`15 / 100 / 400 / 2,000 /
  10,000` plus matched-share `0.1% / 1%`), `B15`, and client lookup accuracy on held-out vectors.
- Test whether a single 6M-row top network (or `net-c100` trained on `2^15` centroids) still holds
  global order at 1B+ scale, or whether the top level needs to grow from `2^15` to `2^16` / `2^17`.

---

## 3. Full validation of Round 6 outskirt seeding & large-scale surgery

**Background.** Round 6 far-novel outskirt seeding ([`basemap/recipe/update.py`](../basemap/recipe/update.py),
[`r6_outskirts_sequence.py`](campaigns/2026-11_recipe/local_surgery_20261123/r6_outskirts_sequence.py))
eliminated the hubness pile-up in Rounds 4–5 and beat Round 5 on every far-novel collection (`+3.5`
to `+12.7` points at `10,000`, auto-pairing RxRx3 beside RxRx1), with `100.0%` of base rows unmoved.
However, it has only been measured on **one seed in the forward 7-dataset order on 19.3M MONET**
(plus the 2D plane test).

**What to test next:**
- Run Round 6 across the full **2-order × 3-seed** matrix (matching Round 4's protocol), including
  reversing `rxrx1`/`rxrx3` arrival order and mixing near-novel and far-novel collections inside a
  single batch (where a batch's global `far_ratio` might average a near-novel and a far-novel
  sub-population together — per-component / per-cluster `far_ratio` may be needed!).
- Run local surgery on the **103.6M MONET** map, on **text embeddings** (MiniLM / Jina / OpenAlex),
  and on a **second image encoder** (e.g. SigLIP 2).
- Add fast pre-screening for **large familiar batches** (>5M rows, where `fit_all` takes tens of
  GPU-minutes), investigate causal streaming triggers for multi-round growing domains without
  hindsight refit, and decide whether to promote existing-cell overload splitting
  (`overload_factor`) into `basemap/recipe/update.py`.

---

## 4. Fast, network-free top level that holds order past 2,000 neighbors (including 3D SOM & `umap-learn`)

**Background.** In Part J and Part L ([`g2-learning.md`](lab-notes/campaigns/basemap-ruler-20261109/g2-learning.md),
[`g10-report.md`](lab-notes/campaigns/basemap-ruler-20261109/g10-report.md),
[`g11-report.md`](lab-notes/campaigns/basemap-ruler-20261109/g11-report.md)):
- A 1-second cuML UMAP of the `2^15` centroids replaces the 3-hour N6 top network out to `400–2,000`
  neighbors on MONET and MiniLM, but loses `1.1–4.8` points at `10,000` and failed `fineweb-jina` at
  `2,000` (`−2.8`). Starting `umap-learn` from N6's positions recovered all of MiniLM's `10,000`
  loss and half of MONET's.
- Note on `cuML` vs. standard `umap-learn`: `cuML 25.02` was used in G2/L1 mostly as carry-over from
  the 262K/4M/8M GPU UMAP runs, and could not take custom `init` positions. At `32,768` points,
  even `umap-learn 0.5.12` on CPU only took `10–17` seconds in G2 (`g2-learning.md`), supports
  custom initializations, avoids the RAPIDS dependency, and was never benchmarked fresh against
  `cuML` fresh — and **`umap-learn 0.6`** brings further performance and algorithmic improvements
  over `0.5`.
- `net-c100` (a ~25-minute network trained directly on the `2^15` centroids) matched N6 to `2,000`
  on both MiniLM and MONET, but wasn't run on the fresh Part L spaces (`fineweb-jina`, `jina30m`,
  `wiki-minilm`) and still trails N6 slightly at `10,000` on MONET (`63.4` vs `64.7`).

**What to test next:**
- **3D Self-Organizing Map (SOM) for the `2^15` top:** `2^15 = 32,768 = 32 × 32 × 32` is an exact
  3D lattice. A PCA-initialized batch cosine 3D SOM streams linearly over 100M–1B+ vectors (or fits
  directly on the `2^15` e-means centroids in ~1–2 minutes on GPU) with guaranteed uniform spacing
  (`NN gap = 1.0`, well-conditioned local charts for `chain_step`, and a free 3D U-matrix). Because
  a filled cube risks the Part H1 "no-gaps" / fold-seam problem, test three variants:
  1. **Plain `32³` SOM** (direct lattice positions).
  2. **Oversized lattice (`36³`–`40³`) with empty bridge nodes dropped**, carving natural empty
     canyons between unrelated semantic continents.
  3. **SOM-initialized `umap-learn` (or U-matrix-weighted spring relaxation)**, testing whether a
     fast SOM provides the same global scaffold at `2,000–10,000` that N6 gave `umap-net` in G2.
- **Standard `umap-learn 0.6` fresh vs. `cuML` and `net-c100`:** benchmark `umap-learn 0.6` (CPU,
  no RAPIDS stack) and `net-c100` across `fineweb-jina`, `jina30m`, MiniLM, and MONET to see if a
  fast, portable, network-free top can drop the 6M-row graph + 3-hour N6 training step without
  giving up `2,000–10,000` global order.

---

## 5. 2D plane maps: placement clumping & far-range loss

**Background.** The 2026-11-28 2D experiment
([`map2d_20261128/`](campaigns/2026-11_recipe/map2d_20261128/), logged at the top of
[`basemap-log.md`](lab-notes/basemap-log.md)) ran the exact same `c18-15` chain and Round 6 surgery
in 2D on 19.3M MONET:
- 2D kept the near range (`98.72 / 94.78 / 87.08` vs 3D `98.70 / 94.99 / 87.80` at `15 / 100 / 400`),
  but lost `9–10` points at `2,000 / 10,000` (`61.10 / 44.07` vs `70.85 / 52.85`), and near-novel
  docked arrivals (`bl250k`, `prelinger`) lost `6–13` points at `400–2,000` due to 2D crowding.
- At quadtree depth 13, `83.9%` of rows still sat in cells of >64 points (comparable to `78.0%` for
  a 3D octree at depth 13) because the `0.45` chain placement radius packs rows tightly around each
  centroid.

**What to test next:**
- Spread rows inside the placement rule (or via a bounded local repulsion pass) instead of only in
  the client renderer, and measure the tradeoff against `wide15` / `B15`.
- Scale the 2D outskirt ring radius and docking clearances relative to the 2D map radius rather than
  reusing 3D constants.

---

## 6. Encoder swaps & multi-encoder maps without rebuilding

**Background.** The Plato, Embedding Push, and Mid-Layer Bridge campaigns
([`campaigns/2026-11_encoder_swaps/`](campaigns/2026-11_encoder_swaps/),
[`basemap-log.md`](lab-notes/basemap-log.md)) tested upgrading an encoder while keeping a map's
layout fixed:
- Same-family swaps work well (e.g., DINOv2 base ↔ giant keeps `86–88%` of rows in their room;
  MiniLM → Nomic on 5M text reaches `0.959 / 0.986` of native at `15 / 100` with `79.7%` rooms
  kept), **but** room exemplars still churn heavily and **local surgery right after an encoder swap
  fails on new territory** (`0.60` of native at `15`, `−0.8` to `−1.1` on existing rows).
- Cross-objective vision swaps (DINOv2 ↔ SigLIP 2) and fused two-encoder maps missed their quality
  bars, and mid-layer representations did not beat pooled final embeddings under the deciding
  readings.

**What to test next:**
- Understand why post-swap surgery degrades on novel territory (mismatch between old-encoder room
  geometry and new-encoder novelty/docking geometry) and whether anchoring new arrivals via the
  post-swap centroid table + Round 6 outskirts recovers quality.
- Test whether partial/localized relayout of just the predictable "jumper" rows (which Embedding
  Push showed have AUROC `0.81–0.85` from the old map alone) can preserve room stability during a
  same-family encoder upgrade.
