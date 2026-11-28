# Gate G4: Part D report (e-means for the centroid layer)

Part D ran from November 11, 10:35 PM ET, to November 12, about 1 AM ET, on the GPU freed by C4. Pages: `d1-learning.md`, `d2-learning.md`, `d3-learning.md`.

**D0, environment.**
- **Package:** `gsv:/data2/latent-basemap-research/ruler-20261109/env/emeans` (faiss-cpu 1.16.0, torch 2.11.0+cu128, Triton). `from faiss.contrib.e_means import Emeans` imports.
- **Backend:** on the RTX 5090, `recipe["assignment_backend"]` is `triton`. The README does not list RTX 50, but the backend works without falling back to plain PyTorch.
- **Finite inputs:** asserted before every fit, and per batch on the GPU in D2.

**D1: pass.** All arms are fitted on C1's 2M training rows. The global arms were swapped into C1's tiles by member majority, since C3 did not run.

| Arm | 65K: topic / top 0.1% / B15 | 262K: topic / top 0.1% / B15 | Fit time 65K, 262K |
| --- | --- | --- | --- |
| tiles-lloyd (C1) | 72.1 / 73.0 / 6.62 | 74.96 / 75.1 / 8.42 | 128 s, 65 s (CPU) |
| global-lloyd (faiss GPU) | 71.0 / 73.1 / 6.62 | 74.8 / 74.9 / 8.59 | 97 s, 337 s |
| emeans-2 | 71.4 / 74.0 / 6.84 | 75.4 / 76.2 / 8.64 | 4.3 s, 10.3 s |
| emeans-5 | 72.4 / 74.7 / 7.37 | **75.6 / 77.2 / 9.24** | 6.8 s, 23.4 s |

- **Pass.** e-means is within 1 point of tiles-lloyd on topic retention and better on top 0.1%, at 14 to 33 times less wall time than global Lloyd.
- **Even masses help.** The concern that they would hurt did not show up: e-means has the evenest masses and the best quantization on unseen points, and gives the best cells.
- **R1%** is 1 to 2 points lower for global arms, because 15 to 21% of their members fall outside the assigned tile.

**D2: 100M MiniLM rows, 3 epochs, one GPU.**
- **2^18 centroids:** 0.21 GPU-hours, read-bound after the first pass.
- **2^21 centroids:** 0.74 GPU-hours, compute-bound. No IVF-assisted assignment was needed.
- **Totals.** Both fits used about 19 GB of GPU memory. Together they took 0.95 GPU-hours, plus 0.13 lost to a host-memory kill on the first 2^21 attempt (since fixed by streaming 1M-row pieces), against the 3-hour stop.
- **Data issue.** 3,128 all-zero MiniLM rows were found in one fineweb shard and excluded.

**D3: centroid tree (512 / 8,192 / 262K) on OpenAlex.**

| Tree | Beam 1 | Beam 4 | Beam 16 | Level 1, 2, 3 topic purity | Field purity | Query's true top 1% in own cell |
| --- | ---: | ---: | ---: | --- | --- | --- |
| top-down | 55.4% | 88.9% | 98.4% | 13.6, 32.5, 44.1% | 54.6, 61.7, 67.5% | 10.7, 1.2, 0.08% |
| bottom-up | 46.3% | 82.0% | 96.4% | 12.8, 33.4, 45.2% | 53.8, 61.7, 68.0% | 9.9, 1.4, 0.09% |

For comparison, the September tree had 93.9% and 86.3%. Greedy descent needs beam 16 to be reliable, and flat search over 262K leaves is cheap on a GPU. Levels read as fields, not topics. A point's semantic neighborhood spreads across many cells even at 512.

**Cost.**
- **GPU:** D1 about 0.35 GPU-hours of GPU work, or 0.9 hours of lease time, since layout and placement ran under the lease (the plan said about 1). D2 1.08 including the failed attempt (at most 3). D3 about 0.15.
- **CPU:** D1 about 2 core-hours for layouts and placement (plan 20), D3 under 0.2 core-hours (plan 10).

**What it changes for a 100M build.**
- **Clustering is cheap now.** It is 0.2 to 0.7 GPU-hours, no longer a stage to plan around (G3 forecast).
- **Fit centroids globally.** They do at least as well as per-tile ones, so the build can fit them once over all rows, and the tile question (C3) becomes independent of how centroids are made.
- **A tree is for level of detail, not routing.** A centroid tree is useful for drawing coarse levels, which show fields. For routing it is worse than flat GPU search unless the beam is wide.

**Storage.** The large outputs (D2 centroids, D3 trees, the last D1 cell) are in `gsv:/data/latent-basemap/ruler-20261109-overflow/`, because /data2 was under its 60 GiB floor from another session's downloads. Small records stay under `gsv:/data2/latent-basemap-research/ruler-20261109/d/`.
