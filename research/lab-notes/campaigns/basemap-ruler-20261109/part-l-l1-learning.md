# Part L, L1: the top level and the far range

**Why.** J1's chain (fine-18-15) is the working build on both spaces, with the N6 network placing only the 2^15 level. L1 asks whether a different top for that level, ideally one needing no trained network, keeps the chain's near range, wins back the far range the chain gives up, and how much of the far range any 3D layout can hold at all.

**Run.** Started 2026-11-17 7:29 PM Eastern. The GPU driver fault on November 18 at 5:20 AM stopped it about a third of the way through. It was resumed after the reboot under the recovery plan (`guides/plan-recovery-20261118.md`) and finished at 4:18 PM. The fail-closed GPU wait (latent-basemap `ad45b58`) applied to every resumed step. Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/l1.py`, `l1_summary.py`, lanes `l_gpu.sh`, `l_gpu_resume.sh`, `l_gpu_refs.sh`, `l_cpu1.sh`. Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/l/l1/` (`summary.json` holds every number on this page).

**Not run:** the MONET 8M yardstick. It was the job on the GPU when the driver faulted. The owner chose to skip it (recovery decision D1) because a repeat would need someone to reboot the machine by hand. The MiniLM 8M yardstick did run.

## Headline

- **No top passes L1's line on either space.** Every top except `disp` and the wide UMAPs keeps the working chain within 0.5 points from 15 to 2,000 neighbors. None reaches the network alone at 10,000 neighbors, and none wins back half of the chain's loss in the share at 1%.
- **Best trade: `net-c100`.** It is a network trained for 100,000 updates on the 2^15 centroids and their own 15-NN graph: 25 minutes of GPU on MiniLM and 29 on MONET, against 2.9 hours for the row-trained N6. It matches the working chain from 15 to 2,000 neighbors (all paired differences within ±0.2 and inside their intervals). It gains 0.7 and 1.0 points in the share at 0.1%, and gives back 0.3 and 1.3 at 10,000 and 0.5 and 0.3 in the share at 1%. The 650,874-update version (`net-c650`, 3.4 and 2.8 GPU-hours) is no better.
- **The best network-free top is `umap-fresh`**, a cuML UMAP of the 2^15 centroids, which is what L2's frozen recipe uses. It holds 15 to 400 neighbors and costs 0.3 to 0.4 at 2,000. The far range is where it loses: −1.1 (MiniLM) and −4.8 (MONET) at 10,000, and −2.0 and −2.3 in the share at 1%.
- **The yardstick says the far range is mostly missing from any 3D layout we can fit.** A fresh 3D UMAP of a 4M uniform sample, scored against the sample's own truth at k scaled to the same share of the collection, holds 24 to 68 at 15 and 18 to 52 at 10,000. The same rows at their working-build positions hold 91 to 99 at 15 and 25 to 65 at 10,000. The network alone is the only map that is flat across depth.

## Scores at full size (seed 0, development queries, outside group)

Wider score = share of a query's k nearest map rows that are in its true top 0.1%. The shares are the **strict** ones: the share of a query's true top 0.1% (or 1%) found within its nearest 0.1% (or 1%) of the map. They are not the ruler's R0.1% and R1% (see K1). MiniLM 84.7M, 2,890 queries; MONET 69.7M, 4,096.

| Space | Top (2^15 level of the chain) | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM | *flat 2^21 (reference, no chain)* | 97.1 | 68.2 | 45.7 | 37.8 | 32.4 | 18.7 | 22.5 | 9.8 |
| | *network alone (reference)* | 41.3 | 41.0 | 40.5 | 39.2 | 35.9 | 21.4 | 25.0 | 0.3 |
| | **net-rows (working build)** | 97.5 | 88.9 | 76.6 | 57.6 | 33.6 | 16.0 | 19.7 | 9.4 |
| | net-c650 | 97.4 | 88.8 | 76.5 | 57.5 | 33.8 | 16.9 | 19.3 | 9.2 |
| | **net-c100** | 97.4 | 89.0 | 76.6 | 57.4 | 33.2 | 16.7 | 19.1 | 9.2 |
| | umap-fresh-s0 | 97.5 | 89.0 | 76.7 | 57.4 | 32.5 | 14.9 | 17.6 | 9.3 |
| | umap-net-s0 | 97.4 | 89.0 | 76.5 | 57.4 | 33.6 | 15.5 | 18.6 | 9.3 |
| | umap-netc-s0 | 97.4 | 89.0 | 76.6 | 57.4 | 33.3 | 15.4 | 18.7 | 9.2 |
| | umap-w50-s0 | 97.5 | 89.2 | 76.7 | 57.3 | 29.0 | 13.3 | 18.4 | 9.5 |
| | umap-w200-s0 | 97.4 | 89.1 | 76.7 | 57.1 | 26.7 | 11.4 | 18.4 | 9.4 |
| | disp (chain rule) | 97.4 | 88.0 | 75.2 | 55.9 | 34.0 | 16.2 | 19.7 | 9.4 |
| MONET | *flat 2^20 (reference, no chain)* | 99.4 | 90.6 | 79.3 | 74.5 | 68.5 | 43.7 | 37.9 | 12.6 |
| | *network alone (reference)* | 77.3 | 77.4 | 77.1 | 76.0 | 71.2 | 46.2 | 39.0 | 1.3 |
| | **net-rows (working build)** | 99.4 | 97.2 | 91.4 | 81.7 | 64.7 | 39.9 | 36.2 | 11.3 |
| | net-c650 | 99.4 | 97.1 | 91.4 | 81.6 | 63.7 | 41.0 | 36.1 | 11.5 |
| | **net-c100** | 99.4 | 97.0 | 91.5 | 81.6 | 63.4 | 40.9 | 36.0 | 11.6 |
| | umap-fresh-s0 | 99.4 | 97.2 | 91.5 | 81.3 | 59.9 | 35.4 | 33.9 | 11.7 |
| | umap-net-s0 | 99.5 | 97.1 | 91.4 | 81.6 | 62.6 | 38.3 | 36.7 | 11.7 |
| | umap-netc-s0 | 99.5 | 97.2 | 91.6 | 81.5 | 62.3 | 38.3 | 36.6 | 11.5 |
| | umap-w50-s0 | 99.4 | 97.1 | 91.4 | 80.3 | 54.8 | 33.7 | 35.0 | 11.7 |
| | umap-w200-s0 | 99.5 | 97.1 | 91.5 | 79.6 | 49.7 | 29.3 | 35.3 | 11.7 |
| | disp (chain rule) | 99.4 | 96.8 | 91.0 | 80.6 | 65.5 | 40.2 | 36.2 | 11.6 |

The two reference rows were scored by L1's own scorer on J1's layers, read in place. They reproduce J1's wider score exactly, which checks the scorer and the row order.

Paired against the working chain (mean difference and 95% interval over queries):

| Top | MiniLM 2,000 | MiniLM 10,000 | MiniLM share 1% | MONET 2,000 | MONET 10,000 | MONET share 1% |
| --- | --- | --- | --- | --- | --- | --- |
| net-c650 | −0.18 ± 0.19 | +0.23 ± 0.36 | −0.40 ± 0.21 | −0.07 ± 0.22 | −1.08 ± 0.44 | −0.10 ± 0.28 |
| net-c100 | −0.19 ± 0.19 | −0.34 ± 0.39 | −0.53 ± 0.22 | −0.04 ± 0.22 | −1.29 ± 0.44 | −0.26 ± 0.29 |
| umap-fresh-s0 | −0.28 ± 0.18 | −1.07 ± 0.38 | −2.04 ± 0.23 | −0.43 ± 0.24 | −4.79 ± 0.51 | −2.31 ± 0.30 |
| umap-net-s0 | −0.25 ± 0.18 | +0.05 ± 0.38 | −1.05 ± 0.20 | −0.11 ± 0.24 | −2.15 ± 0.46 | +0.50 ± 0.27 |
| umap-netc-s0 | −0.20 ± 0.19 | −0.30 ± 0.39 | −0.92 ± 0.20 | −0.16 ± 0.23 | −2.40 ± 0.47 | +0.34 ± 0.27 |
| umap-w50-s0 | −0.31 ± 0.18 | −4.53 ± 0.42 | −1.31 ± 0.21 | −1.41 ± 0.26 | −9.98 ± 0.58 | −1.26 ± 0.30 |
| umap-w200-s0 | −0.52 ± 0.19 | −6.90 ± 0.45 | −1.23 ± 0.21 | −2.05 ± 0.29 | −15.05 ± 0.64 | −0.93 ± 0.29 |
| disp | −1.76 ± 0.26 | +0.47 ± 0.11 | +0.06 ± 0.01 | −1.04 ± 0.20 | +0.76 ± 0.11 | +0.03 ± 0.01 |

## The pass line

A top passes when (a) it keeps the working chain within 1 point at 15, 100, 400 and 2,000 on both spaces, (b) it wins back at least half of the chain's share-at-1% loss against the flat fine file, and (c) it is not below the network alone at 10,000.

- **(b) needs** at least 21.1 on MiniLM (chain 19.7, flat 22.5) and 37.0 on MONET (chain 36.2, flat 37.9). The best tops reach 19.7 (`disp`) and 36.7 (`umap-net-s0`). On MONET, `umap-net` (+0.50 ± 0.27) and `umap-netc` (+0.34 ± 0.27) are 0.3 to 0.4 under the line. That is within one seed's spread of the line ("at the line"), but they fail it on MiniLM by 2.4 points.
- **(c) needs** 35.9 (MiniLM) and 71.2 (MONET) at 10,000. The best top is `disp` at 34.0 and 65.5.
- **(a)** holds for every top except `disp` (MiniLM −1.8 at 2,000) and the wide UMAPs on MONET (−1.4 and −2.1 at 2,000).
- **Seeds.** Full-size maps were built for seed 0 only (CPU ceiling, by design). Per-level error has three seeds for every UMAP arm, with a seed spread of at most 0.5 points. The full-size gaps at the failing measures (1 to 15 points) are far outside that spread, so the three-seed reading does not change the verdict.
- **So L1 names no top.** This matches what the recipe recorded when it was frozen (05:08 UTC, from the MiniLM first score set: no network-free top passes), so L2's fallback top, cuML UMAP of the 2^15 centroids with seed 0, stands. The frozen recipe quoted the line as 21.45; with the flat file now scored by the same scorer it is 21.1. Either way no top reaches it.

## Per-level error (levels 15 and 18, mean over three seeds where the arm has one)

Share of each centroid's k nearest centroids on the map that are inside its true top 0.1% (k = 15, 100) or top 1% (k = 400, 2,000) of that level:

| Top | MiniLM L15 k15 | L15 k100 | L18 k15 | L18 k100 | L18 1% k400 | MONET L15 k15 | L15 k100 | L18 k15 | L18 k100 | L18 1% k400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| net-rows | 43.0 | 17.0 | 69.7 | 36.7 | 60.1 | 64.1 | 21.2 | 83.3 | 59.9 | 78.2 |
| net-c650 | **54.1** | 18.5 | **72.5** | **41.7** | **64.2** | **68.9** | 22.4 | 83.1 | 61.1 | **80.3** |
| net-c100 | 52.6 | 18.3 | 72.3 | 40.8 | 63.2 | 68.0 | 22.2 | 83.3 | 60.6 | 79.5 |
| umap-fresh (3) | 40.8 | 15.8 | 69.8 | 35.6 | 51.0 | 54.2 | 19.9 | 79.6 | 52.6 | 67.2 |
| umap-net (3) | 44.8 | 16.9 | 71.7 | 38.5 | 55.8 | 59.8 | 21.4 | 82.5 | 56.9 | 73.6 |
| umap-netc (3) | 44.9 | 16.9 | 71.9 | 38.6 | 55.8 | 59.5 | 21.4 | 82.5 | 56.9 | 73.6 |
| umap-w50 (3) | 33.2 | 15.2 | 65.6 | 30.0 | 49.5 | 47.8 | 19.7 | 75.1 | 47.0 | 67.4 |
| umap-w200 (3) | 24.1 | 13.0 | 61.6 | 23.9 | 44.9 | 37.9 | 17.8 | 70.6 | 39.9 | 63.9 |
| disp | 43.0 | 17.0 | 69.1 | 37.7 | 60.7 | 64.1 | 21.2 | 83.6 | 60.8 | 78.5 |

- A network trained on the centroids places its own level much better (MiniLM L15 k15 43.0 → 54.1, as G5 found at 2^18), and the gain carries one level down. It does **not** reach the full-size map: at full size, `net-c650` and `net-c100` equal the working chain. Errors at the 2^15 level wash out in the chain once 2^18 and the finest level are placed against it.
- Wider UMAP graphs are worse at every level, the opposite of the hope that a 50- or 200-neighbor graph would hold the far range better.

## The yardstick: what a 3D layout of a uniform sample can hold

A uniform sample per space. cuML UMAP 3D (15 neighbors, `min_dist` 0.1, cosine) with two runs; seeded brute-force kNN at 4M, unseeded nn_descent at 8M. 4,096 sampled rows serve as queries against the sample's own exact truth, with their own row excluded. "Scaled" k is the same share of the collection as 15 / 100 / 400 / 2,000 / 10,000 at full size; "plain" k is k itself. Two-run means for UMAP (the runs differ by at most 0.4).

| Sample (full size) | Positions | 15 | 100 | 400 | 2,000 | 10,000 (scaled) | 15 | 100 | 400 | 2,000 | 10,000 (plain) | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex 4M (18.27M) | working build | 91.2 | 86.2 | 73.4 | 45.0 | 24.6 | 88.0 | 71.7 | 46.5 | 25.5 | 11.4 | 18.9 | 22.8 | 14.8 |
| | network | 47.2 | 46.9 | 45.4 | 40.9 | 28.7 | 47.0 | 45.2 | 41.3 | 29.6 | 13.5 | 22.5 | 25.6 | 2.8 |
| | fresh UMAP of the sample | 33.1 | 31.2 | 28.3 | 22.8 | 16.0 | 31.7 | 27.9 | 23.2 | 16.4 | 9.3 | 13.2 | 21.7 | 5.4 |
| MiniLM 4M (84.7M) | working build | 94.9 | 87.7 | 76.1 | 55.8 | 30.3 | 78.9 | 54.9 | 32.3 | 18.1 | 8.7 | 13.8 | 19.9 | 15.1 |
| | network | 36.1 | 36.3 | 36.3 | 35.5 | 32.4 | 36.3 | 35.4 | 32.9 | 25.1 | 12.4 | 19.7 | 25.6 | 1.5 |
| | fresh UMAP of the sample | 24.6 | 23.7 | 22.8 | 20.9 | 17.9 | 23.0 | 20.8 | 18.2 | 13.7 | 8.1 | 11.3 | 21.1 | 3.1 |
| MiniLM 8M (84.7M) | working build | 97.3 | 89.2 | 76.7 | 56.6 | 30.9 | 85.5 | 64.2 | 44.3 | 23.6 | 12.5 | 13.9 | 19.8 | 15.5 |
| | network | 37.3 | 37.5 | 37.0 | 36.1 | 33.1 | 37.1 | 36.6 | 35.2 | 29.9 | 17.9 | 19.8 | 25.6 | 1.1 |
| | fresh UMAP of the sample | 31.1 | 30.9 | 29.9 | 27.5 | 23.3 | 30.7 | 28.6 | 25.9 | 20.4 | 12.7 | 13.8 | 22.7 | 3.3 |
| MONET 4M (69.7M) | working build | 99.0 | 96.5 | 91.3 | 81.4 | 64.6 | 93.3 | 82.7 | 67.9 | 51.3 | 22.5 | 40.0 | 36.4 | 21.8 |
| | network | 78.5 | 77.2 | 77.1 | 75.9 | 71.4 | 77.1 | 76.1 | 73.0 | 59.6 | 25.3 | 46.6 | 38.9 | 6.6 |
| | fresh UMAP of the sample | 68.1 | 67.6 | 65.9 | 61.3 | 52.1 | 66.7 | 61.8 | 54.6 | 40.2 | 18.4 | 31.2 | 27.9 | 9.6 |
| MONET 8M | | not run (decision D1) | | | | | | | | | | | | |

- **A fresh 3D UMAP is not a ceiling.** At every scaled depth the working build beats it, by 31 to 70 points at 15 and 8 to 13 at 10,000. The network, trained on the full population, beats it at every depth. So the far-range losses in the tops above are not "what 3D can hold": the network alone holds more at 10,000 on every space (MiniLM 32.4 against 30.3, MONET 71.4 against 64.6, OpenAlex 28.7 against 24.6).
- **Doubling the MiniLM sample to 8M** lifts the fresh UMAP by 6 to 7 points at every scaled depth but leaves the working build and the network within 1 point. The fresh UMAP is limited by its sample, not by being 3D.
- **The far range in the working build is the network's.** At 10,000 (scaled), working build and network differ by at most 7 points on every space. At 15 the working build is 44 to 61 points higher on the text spaces.

## Cost

GPU-stage hours for L1, failures included: about 11 of Part L's 12.15 so far (the pre-crash 9.85 h less about 1 h of L3 naming attempts, plus 2.3 h resumed). Every stage is listed in `gsv:/data2/latent-basemap-research/ruler-20261109/l/gpu-ledger.md`. The resumed steps took 1.94 h (two 100,000-update fits, two score sets, MONET 4M yardstick) and 0.36 h (reference scores). CPU: chain placements of 20 to 25 minutes on 12 processes each, 18 in total, and per-level error for 38 maps. Storage: 17 GiB under `l/l1/`.

## For G11

- **The top of the chain:** keep the row-trained N6 network, or replace it with `net-c100`, which is equal to 2,000 neighbors, slightly worse at 10,000 (−0.3, −1.3), and needs only the 2^15 centroids and 25 GPU-minutes. Nothing here argues for rebuilding the working builds.
- **The far range stays the network's.** No chain top recovers it. Q25 (a network trained on the finest centroids) is the queued test of whether one network can carry the whole map, and it is skipped under the GPU ceiling.
