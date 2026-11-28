# E1 / E2: regrouping the containers (hunt tiles plan, step 1)

> **Correction (2026-11-22, after review).** This page concluded that "box fill is limited by the map itself": the map's
> sheets and strands cap container fill near 3% for any cut, including map-only cuts. **That conclusion was wrong.** The
> numbers below are unchanged and still describe the cuts that were made; the explanation and the "map caps fill" claim do not hold.
>
> - **Why:** every E1/E2 cut grouped nodes from fits that are separate from the map. Those were the 2,049 `labels-l2`
>   sub-containers and the 65,536 2^16 centroids. The chained map places each image in a small ball around its nearest
>   **2^18** centroid, so these nodes carry long tails across the map. Measured: 12.0% (sub-containers) and 8.2% (2^16) of
>   images sit more than one container spacing (0.065) from their node's mean position, against 0.00% for the 2^18 anchors.
>   The "map-only" arm D was therefore k-means over misaligned node positions, not over the map.
> - **The counter-example:** plain 3D k-means at 150 on the raw map positions, scored with the same `shape()`, gives fill 4.75%,
>   57 of 150 in one piece, home 97.2 and true-15 88.28 (the coordinator's check).
> - **Second confounder:** `balance()` merged dwarfs by vector cosine and split giants by vector k-means. That scattered the
>   map-weighted Leiden cuts (arm B) back across the map: 51 of 141 raw groups were merged into b98.
> - **Follow-up:** E3, map-aligned cuts over the 2^18 centroids with a map-aware balance: [e3-c18-cuts.md](e3-c18-cuts.md).

**Run 2026-11-22 on gsv, CPU only.** Plan: `latent-labs/guides/plan-hunt-tiles-three-tiers-20261122.md`.
Code: `gsv:~/code/latent-hunt-lab-tiles/pipeline/cluster/regroup.py` (branch `tiles-20261122`), curve `regroup_curve.py`.
Cuts and scores: `gsv:/data2/hunt-lab/cluster/work/e/` (`<cut>.npy`, `scores.json`).

## How each cut is scored

The same scores for every cut, so they all go in one table:

- **true-15:** the share of each image's 15 true neighbours that sit in its own container. Same queries as the ruler.
- **home:** the share of images whose own container's centre is the nearest one on the map (C8).
- **Shape numbers:** each container's members go into their own cube at g = 16 (the map positions in M1's `coords3d`; 0.5 to 99.5 percentile; 4% pad). A cell counts if it holds at least max(3, 0.05%) of the container's images. Then:
  - **fill:** the occupied cells ÷ their bounding box;
  - **aspect:** the longest side of that box ÷ its shortest;
  - **one piece:** the container is a single component after `build_hull`'s closing (radius g/3);
  - **wrap:** the closed shape ÷ the container's own cells.

The scorer reproduces the plan's numbers for today's 145 containers: fill 2.23%, aspect 1.23 (90th percentile 1.6), 2 of 145 in one piece, wrap 4.22. It also gives true-15 89.65 and home 67.25.

Cut sizes come from Leiden (CPM) over a node graph, using a resolution search toward the target k, then F4's balancing (giants split, dwarfs merged). The k in the table is after balancing, so a target of 150 often ends near 100. Nodes are one of two kinds:

- the 2,049 sub-containers (mean PCA-768 vectors and mean map positions, weighted by images);
- the 65,536 2^16 centroids ("c16").

## E1: does not pass

| cut | k | true-15 | home | fill % | one piece | wrap | aspect (median / p90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| today | 145 | 89.65 | 67.25 | 2.23 | 2 (1.4%) | 4.22 | 1.23 / 1.60 |
| E1 Leiden ~300, vector graph | 283 | 87.33 | 62.28 | 1.85 | 3 (1.1%) | 4.58 | 1.23 / 1.74 |

The line was: fill at least doubles (to 4.46%), at least a quarter of containers in one piece, and true-15 within 3 points.

- **Fill** went down, to 1.85%.
- **One piece:** 1.1% of containers, against the 25% the line asks for.
- **true-15:** −2.3 points, inside the limit.

E1 fails, so E2 ran.

## E2: every arm, both node levels

The E2 line: true-15 at least 86.65 (3 points below today's 89.65).

| arm | nodes | target | k | true-15 | home | fill % | one piece | wrap | note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A repair (today) | sub | 145 | 145 | 89.30 | 71.39 | 2.10 | 4 | 4.23 | |
| A repair (E1 cut) | sub | 300 | 283 | 87.16 | 65.26 | 1.83 | 2 | 4.72 | |
| B a = 0 | sub | 150 | 113 | 90.04 | 73.03 | 2.31 | 0 | 4.16 | |
| B a = 0.25 | sub | 150 | 105 | 89.96 | 76.32 | 2.37 | 1 | 4.13 | |
| B a = 0.5 | sub | 150 | 111 | 89.77 | 77.84 | 2.34 | 2 | 4.29 | |
| B a = 0.75 | sub | 150 | 116 | 89.59 | 76.14 | 2.40 | 3 | 4.29 | |
| **B a = 1** | **sub** | **150** | **98** | **89.47** | **75.86** | **2.50** | **2** | **4.09** | **built** |
| C both-ways | sub | 150 | 100 | 90.34 | 73.34 | 2.42 | 1 | 3.99 | |
| D map only | sub | 150 | 150 | 87.65 | 75.11 | 2.26 | 0 | 4.12 | |
| B a = 0 | sub | 300 | 231 | 87.74 | 64.75 | 1.88 | 2 | 4.71 | |
| B a = 0.25 | sub | 300 | 315 | 86.20 | 64.36 | 1.83 | 5 | 4.71 | below the line |
| B a = 0.5 | sub | 300 | 249 | 87.01 | 68.04 | 1.88 | 1 | 4.51 | |
| B a = 0.75 | sub | 300 | 235 | 87.34 | 70.90 | 1.95 | 2 | 4.59 | |
| B a = 1 | sub | 300 | 248 | 86.73 | 70.17 | 1.98 | 5 | 4.65 | |
| C both-ways | sub | 300 | 227 | 88.02 | 66.70 | 1.95 | 1 | 4.46 | |
| D map only | sub | 300 | 299 | 85.16 | 68.93 | 1.95 | 2 | 4.47 | below the line |
| B a = 0 | c16 | 150 | 126 | 90.01 | 73.67 | 2.01 | 0 | 4.52 | |
| B a = 0 | c16 | 300 | 256 | 88.09 | 73.23 | 1.81 | 1 | 4.64 | |
| B a = 0.5 | c16 | 150 | 114 | 89.94 | 77.15 | 2.08 | 0 | 4.43 | |
| **B a = 1** | **c16** | **150** | **59** | **89.89** | **69.01** | **3.33** | **0** | **3.28** | **highest fill within the line** |
| B a = 0.5 | c16 | 300 | 256 | 87.81 | 76.54 | 1.87 | 1 | 4.60 | |
| B a = 1 | c16 | 300 | 122 | 88.05 | 66.03 | 2.53 | 1 | 3.80 | |
| C both-ways | c16 | 150 / 300 | 1,012 | 81.48 | 58.43 | 1.53 | 9 | 5.13 | 6,603 raw pieces, below the line |
| D map only | c16 | 150 | 150 | 86.46 | 81.55 | 2.97 | 2 | 3.37 | 0.19 below the line |
| D map only | c16 | 300 | 300 | 84.14 | 78.64 | 2.40 | 4 | 3.93 | below the line |
| B a = 1 c16, snapped to sub | sub | 150 | 59 | 90.69 | 68.60 | 2.68 | 0 | 4.07 | 82.5% of images keep their container |
| B a = 1 c16 at 300, snapped | sub | 300 | 122 | 89.03 | 66.39 | 2.26 | 3 | 4.20 | 80.2% kept |
| D map c16, snapped | sub | 150 | 150 | 88.24 | 79.48 | 2.27 | 0 | 4.33 | 78.6% kept |

Notes on the table:

- **"Snapped":** a centroid-level cut moved onto the 2,049 sub-containers, with each sub-container going to the container that holds most of its images. This makes it nest under the existing sub-containers, so their parts can be reused.
- **B at a = 0 over the centroids** finished after the build started. Like the sub-level runs, it had the lowest fill of the B arms (2.01% and 1.81%), so the choice stands.
- **Leiden time:** the c16 runs took 43 to 61 minutes each, against the "minutes" the plan estimated from the BL sweep.

![neighbours kept against box fill](e2-curve.png)

## What it shows

- **Box fill is limited by the map itself, not by the cut.** Even cutting the map directly (arm D) moves median fill only from 2.2% to 3.0%, and almost no container ends up in one piece.
  - The images lie on sheets and strands in 3D. A region of the map at g = 16 fills 2 to 3% of its box, however it is cut.
  - The plan's "not elongated, stringy" reading holds: aspect stays at 1.14 to 1.23 for every arm.
- **The map graph raises home agreement more than fill.** Home goes from 67 to 76–82, and wrap falls from 4.2 to 3.3–4.1.
- **true-15 survives the map graph.** At target 150 the B arms keep 89.5 to 90.0 (today 89.65). The likeness cost appears only at map-only (D) or at k of about 300.
- **About 300 containers is worse on every number** (E1, and every arm at 300): fill falls to about 1.9%, true-15 drops 2 to 3.5 points, and home falls.

## Decision (owner rule, applied without stopping)

**Rule:** the highest box fill with true-15 within 3 points.

**The rule's winner:** B a = 1 over the 65,536 centroids. Fill 3.33%, true-15 89.89, 59 containers.

**Built instead:** `e2-B-a1.00-150`, the same arm and setting run over the 2,049 sub-containers. 98 containers; fill 2.50% (+0.27); true-15 89.47 (−0.18); home 75.86 (+8.6); wrap 4.09. World name: `world-monet-v1-leaf16-b98`.

Why not the literal winner:

1. **It does not nest the 2,049 sub-containers.** Building it means re-cutting the sub-containers and leaves, and their shells, mosaics, names and tiles. That rebuilds the hunt world, which E1/E2 was not meant to do ("leaves, interiors, interior atlases, sub-container pictures and names are reused unchanged"). Snapping it onto the sub-containers keeps 82.5% of images in place and drops fill to 2.68%.
2. **59 containers is far below the mobile tier's 150 to 300.** A container would average 35 sub-containers, which is a heavy sub-world on a phone. 98 is also below 150, but it is the nearest of the cuts that nest and beat today's fill.

All of this is open to the owner. If the 150-to-300 count matters more than fill, the cut to take is D map only over the sub-containers at 150 (k 150, fill 2.26, true-15 87.65), and the same build script makes it a world in about 3 minutes.

## Names on the built cut (read)

Naming cost $0.0512: captions $0.0281 and names $0.0231, from `anthropic/claude-haiku-5.5` through OpenRouter on 98 contact sheets. Run: `gsv:/data2/hunt-lab/naming/tiles-b98-l1/`.

Most containers read as one subject:

- "Wild bird photographs outdoors";
- "Gemstone ring product shots";
- "Staged kitchens with island seating";
- "Railway tracks and trains";
- "Snowy alpine peaks and lakes".

The map graph does put unrelated material side by side where the map does. A few containers are clearly two subjects, with the sub-container names showing the join:

- 7 "Franchise hero ensembles": anime portraits, Buddha statues, 18th-century women's portraits;
- 8 "Business infographic charts": website mockups, antique maps;
- 76 "Camping tents and campsites": with Gothic vault interiors;
- 78 "Staged Medical Staff Scenes": with fireworks;
- 61 "Modern soldiers with assault rifles": with family shoreline stock photos;
- 81 "Domestic cats": with wolf illustrations.

So the plan's open question has a partial answer. A container that is one region of the map mostly still reads as one subject; about one in fifteen is two.
