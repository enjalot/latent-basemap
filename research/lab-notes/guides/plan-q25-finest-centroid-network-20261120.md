# Plan: Q25, a network trained on the finest centroids, with a Lance arm

Written 2026-11-20. Approved by the owner the same day ("launch it and make sure it talks to Lance so we can use it as a comparison"). For an executing agent.

**The question.** Today the network positions only the 32,768 coarsest centroids and each finer level is placed among its parents (the chain). Q25 trains one network on the finest centroids and positions them directly, with no chain. If that holds from 15 to 2,000 neighbors, one network replaces the chain's levels. If it also holds 10,000 and the share at 1%, it beats the chain where the chain is weakest.

**Why it matters for Lance.** The Lance recipe (`research/campaigns/lance-maps-20261119/g12-report.md`) places partition centroids with a UMAP or a small network and fits a fine level inside each partition. A network over the fine centroids would (a) remove the need for a layout of the partitions, (b) give a position to any new centroid without refitting, which is what Lance's partition splits produce, and (c) possibly lift the far range. It is not expected to fix the text gap at 15 neighbors, which comes from the fine-centroid search across partition edges.

## Arms

The fit is T2's recipe as Q25 specifies it: width 2048, 3D, seed 42, 650,874 updates, trained on the level's centroids with their own exact 15-NN graph. Row positions come from each row's saved 15 nearest finest centroids (`micro_source10`), as in every build. No new search over the rows.

### A. The ruler's working builds (Q25 as written in Part L)

| Order | Space | Centroids | Compare with |
| --- | --- | --- | --- |
| 1 | MiniLM 84.7M | 2^21 | the working chain (97.5 / 88.9 / 76.6 / 57.6 / 33.6), the flat 2^21 file under the row-trained network (97.1 / 68.2 / 45.7 / 37.8 / 32.4), G5's 2^18 result |
| 4 | MONET 69.7M | 2^20 | the working chain (99.4 / 97.2 / 91.4 / 81.7 / 64.7), the network alone (71.2 at 10,000) |
| 5 | OpenAlex 18.27M | 2^20 (Q19's build) | Q19's maps, with topic agreement; only if the ceiling allows |

### B. The Lance arm

On the two Lance spaces, using the passing recipe's own artifacts (32,768 e-means partitions and the fine level inside them, arm N1x; `gsv:/data2/latent-basemap-research/lance-maps-20261119/p2/<space>/`).

| Order | Space | Fine centroids | Compare with |
| --- | --- | --- | --- |
| 2 | MONET pool 19.3M | about 302,000 | N1x with the UMAP top (98.5 / 96.1 / 91.1 / 68.9) and with the small-network top; M1's chain (98.7 / 94.8 / 88.1 / 68.8) |
| 3 | Wikipedia 42.0M | about 656,000 | N1x with the UMAP top (91.8 / 84.6 / 72.4 / 53.4) and the small-network top; L2's recipe (95.9 / 85.6 / 66.6 / 43.4) |

For each Lance space:

- **B1. Full fit** (650,874 updates) on the fine centroids; fine centroids positioned by the network alone; rows placed from their saved fine ids. Same queries and truth as the Lance run, so the scores sit in the same table.
- **B2. Short fit** (100,000 updates, about 25 GPU-minutes). L1 found a short centroid network as good as the long one to 2,000 neighbors. This is the tier a customer could afford.
- **B3. Splits.** P4 recorded the partitions that Lance's `optimize` split after the table doubled (13 on Wikipedia, 16 on MONET). Take the network fitted on the half table's fine centroids, or if none exists fit the short network on them, and position the fine centroids of the split partitions that the network never saw. Compare the rows' scores inside those partitions against refitting, and report how far the centroids land from their refitted positions.
- **B4. The partition centroids themselves** positioned by the same network, so containers and the top-level layout need no separate UMAP. Report the index-only map (rows among 15 nearest partitions) under this layout against P1's.

## Scores and reading

- Every map: the wider score at 15 / 100 / 400 / 2,000 / 10,000, shares at 0.1% and 1%, B15, the per-level error of the finest level, with paired intervals against the map it would replace.
- **Replaces the chain** if within 1 point of the chain (or of N1x on the Lance spaces) at 15, 100, 400 and 2,000 on a space. **Beats it** if it is also not below at 10,000 and at the share at 1%.
- Record wall and GPU time, bytes, and for the Lance arm the cost per million rows beside the G12 recipe's.
- One seed. Say so.

## Limits

- **Ceilings:** 20 GPU-stage hours, 60 CPU-core hours, 30 GiB of new storage, keeping 200 GiB free on `/data2` (269 today) and 400 GiB on `/data`. Failures count. If the ceiling will not cover every arm, drop OpenAlex first, then B3, and say so.
- **GPU rules** unchanged: the lease, the fail-closed wait, the 26 GiB torch cap, one GPU job at a time, stop and report at under 1 GB free or on any driver fault line.
- Development queries only. Persist every model and the centroid positions.
- Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/q25/`. Record: `research/campaigns/basemap-ruler-20261109/q25-learning.md`, with the Lance arm also summarized in `research/campaigns/lance-maps-20261119/q25-lance-learning.md`.

## What to report

One table per space with every arm beside the map it would replace; the Lance table extended with the Q25 rows and their cost; whether one network replaces the chain; what the split test showed; and what this changes in the recipe a Lance user would follow.
