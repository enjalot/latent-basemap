# G2: a fitted layout for the coarsest level

**Why.** I4 showed that a kNN-graph layout holds the 400-neighbor range that the network does not. J1 now needs the network for only the coarsest level, 32,768 centroids. If a layout of those centroids can stand in for the network, the far range no longer depends on network quality, and a map needs no network at all. E1 scored fresh centroid layouts only at 15 neighbors.

**Setup.**
- **Layouts of the 2^15 and 2^18 centroids** of each space (MiniLM 84.7M and MONET 69.7M; at 4M, T3's three cells at 2^15), three seeds each:
  - **fresh:** cuML 25.02 UMAP in 3D, 15 neighbors, min_dist 0.1, cosine, exact kNN, spectral start;
  - **init:** started from the network's positions of the same centroids. cuML 25.02 cannot take initial positions, so this arm is umap-learn 0.5.12 on the CPU with the same settings, on the exact 15-NN graph (J1's graphs). The two arms therefore also differ in implementation.
  - Layouts take about 1 second on the GPU (32K or 262K centroids). umap-learn takes 10 to 17 seconds at 32K and 2 to 3.5 minutes at 262K.
- **Each layout was used as the top of J1's named chain** in place of the network:
  - at 4M, c18-15 with all three seeds of both arms;
  - at full size, c21-18-15 and c20-18-15 with seed 0 of both arms.
- **Scored with J1's measures.**
- **Cut for the CPU ceiling:**
  - The 2^18 layouts were fitted but not scored as chain tops (c21-18 / c20-18). At 4M, 2^18 is the finest level, so no 4M chain can be topped by it.
  - At full size only the named chain's top (2^15) was scored, with one seed per arm. At 4M the three seeds agree within 0.6 points at every k.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/j3.py` (`g2prep`) and `j_umap.py`. Layouts in `gsv:/data2/latent-basemap-research/ruler-20261109/j/<space>/tops/umap-l<b>-{fresh,init}-s<k>.npy`; maps as `<chain>@top=<layout>`.

## Full size

| Space | Top of the chain | 15 | 100 | 400 | 2,000 | 10,000 | B15 | R1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM c21-18-15 | network (N6) | 97.5 | 88.9 | 76.6 | 57.6 | 33.6 | 10.0 | 75.4 |
| | fresh layout | 97.5 | 89.0 | 76.7 | 57.4 | 32.5 | 10.0 | 74.7 |
| | layout from network positions | 97.4 | 89.0 | 76.5 | 57.4 | 33.6 | 10.0 | 75.5 |
| MONET c20-18-15 | network | 99.4 | 97.2 | 91.4 | 81.7 | 64.7 | 11.3 | 90.4 |
| | fresh layout | 99.4 | 97.2 | 91.5 | 81.3 | 59.9 | 11.7 | 90.3 |
| | layout from network positions | 99.5 | 97.1 | 91.4 | 81.6 | 62.6 | 11.7 | 90.9 |

- **At full size a layout of 32,768 centroids replaces the network out to 2,000 neighbors.**
  - Both arms are within 0.4 points of the network-topped chain at 15, 100, 400 and 2,000, on both spaces.
  - Every arm passes J1's lines.
  - On MONET the layouts are slightly better on B15 (11.7 against 11.3). The layout started from network positions is also better on R1% (90.9 against 90.4).
- **The network still holds order at 10,000 neighbors.** A fresh layout loses 1.1 (MiniLM) and 4.8 (MONET) points there. Starting from the network's positions recovers it fully on MiniLM and half on MONET (62.6 against 64.7).
- **So a map needs no network for anything up to about 2,000 neighbors** (out to roughly 3 to 5% of a 2^15 cell's region). The network carries the order beyond that, and MONET's network carries more of it than MiniLM's.

## 4M (three seeds, mean)

| Space | Top of c18-15 | 15 | 100 | 400 | 2,000 | 10,000 | R1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex | network | 87.8 | 71.5 | 46.4 | 25.8 | 11.4 | 74.8 |
| | fresh | 87.9 | 71.5 | 44.5 | 23.2 | 10.3 | 73.6 |
| | from network positions | 87.8 | 71.7 | 46.0 | 24.8 | 10.9 | 74.9 |
| MONET | network | 94.9 | 85.9 | 71.9 | 53.9 | 23.3 | |
| | fresh | 95.1 | 85.7 | 67.9 | 48.3 | 21.4 | 88.6 |
| | from network positions | 95.1 | 86.0 | 69.9 | 51.4 | 22.6 | 89.5 |
| MiniLM | network | 80.3 | 62.0 | 38.5 | 21.2 | 9.9 | |
| | fresh | 80.1 | 62.0 | 38.0 | 20.1 | 8.9 | 67.9 |
| | from network positions | 80.1 | 62.2 | 39.1 | 21.2 | 9.5 | 69.3 |

Topic retention on OpenAlex: 87.1 (fresh) and 86.8 (from network positions), against 86.2 for the network top.

- **At 4M the fresh layout loses 1 to 5 points from 400 neighbors on.** MONET loses most (−4.0 at 400, −5.6 at 2,000). Starting from network positions halves that loss.
- **At 4M, a 2^15 top has about 120 rows per centroid,** against 2,100 to 2,600 at full size. So 2,000 neighbors spans about 16 top centroids at 4M, and one at full size. At 4M, 400 to 2,000 neighbors already reaches across many top centroids. That is where the arrangement of the top level, and so the network's global order, decides. At full size the same thing happens only near 10,000 neighbors.

## What this decides

- **The far range out to 2,000 neighbors no longer depends on network quality.** With fine-18-15, the network places only 32,768 centroids, and a 1-second UMAP layout of those centroids does as well.
- **The network is still worth keeping beyond 2,000 neighbors,** and as the start of the layout. Starting from its positions keeps the global order and costs nothing at the near ranges.
- **Recommended:** the top of the chain from a UMAP layout started from the network's positions. A fresh layout is enough wherever a network is not available.

## Resources

- **GPU:** under 0.1 hours (cuML layouts).
- **CPU:** about 30 core-hours (umap-learn layouts about 0.5; 18 4M cells; 4 full-size placements and their scores).
- **Storage:** about 7 GiB (4 full-size layers and caches, 18 4M cells, layouts under 0.1).
