# I4: a world from centroids at full size (for hunt-lab)

**Why.** Global refinement does not even out the inside of a container, and T4's even interior needed member vectors on a server. I4 builds the three levels from the centroid file alone, on MONET 69.7M (2^20) and MiniLM 84.7M (2^21), and measures them. It builds nothing for the prototypes, and has no pass line. As revised on November 16, the interiors keep the global positions and are cut by I3's three leaf rules, with no centroid refinement.

**Setup.**
- **Level 1:** Q10's Leiden containers (seed 0, about 150) over Q10's centroids, one per 500 rows (139,446 MONET, 169,349 MiniLM).
- **Level 2:** inside each level-1 container, Leiden CPM over that container's own Q10 centroids, using the subgraph of Q10's similarity-weighted 15-NN graph.
  - The target is round(2,048 × the container's share of mass), at least 1. F4's balance rule applies.
  - Scored with Q10's measures against Q10's flat 2,048.
- **Interiors:** 20 level-2 containers spread across sizes (MONET 55 to 100K members, median 31K; MiniLM 2.3K to 116K, median 39K).
  - New items are 1,000 held-out members (10% under 10,000 members), never used to fit anything.
  - **a:** the global positions as they are (H2's and T1's exact placement), on all 20.
  - **d:** T4's server arm on 5 of the 20, as the reference. The kept members are refined (umap-learn, 16-NN, 200 epochs, min_dist 0.1, init at a, mapped back to a's frame), and new items are placed by micro_source10 against their 15 nearest kept members.
- **Leaves on each interior:** I3's three rules: the uniform grid (Q7), the octree splitting cells over 150 rows, and Q9's centroid leaves.
- **Measures:**
  - members: B_k (the share of a sampled member's k nearest map members among its true k nearest) and the top-0.1% share at k = 15, 100 and 400;
  - new items: the same against the kept members;
  - leaf sizes and the share of a member's true 15 in its leaf, and in its leaf or an adjacent leaf (Q9's 26 nearest leaves);
  - the bytes to open a container.
- A first version of I4 (before the revision) also refined each container's centroids and the global layer. It is recorded in `interiors.json` and `score.json`; refinement is dropped from Part I, so it is not reported here.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/i4.py` (`level2`, `members`, `interiors`, `score2`, `client`, `report2`). Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/i/i4/` (`report2.json`, `<build>/level2.json`, `score2.json`, `client.json`).

## Level 2: nesting against a flat 2,048

| Build | Partition | Containers | True-15 share | Top-0.1% share | Median rows | Largest rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MONET 69.7M | level 1 | 158 | 88.6 | 66.6 | 417K | 1.04M |
| | nested level 2 | 2,072 | 78.1 | 31.9 | 31K | 100K |
| | Q10 flat 2,048 | 2,166 | 78.8 | 32.0 | 29K | 82K |
| MiniLM 84.7M | level 1 | 158 | 72.7 | 36.3 | 498K | 1.19M |
| | nested level 2 | 2,073 | 60.7 | 14.9 | 38K | 116K |
| | Q10 flat 2,048 | 1,863 | 61.9 | 15.7 | 42K | 116K |

- **Nesting costs 0.7 points of true-15 share on MONET** and 1.2 on MiniLM. On MiniLM, the flat partition has 10% fewer containers, so part of that 1.2 is just container count.
- Each level-1 container splits into a median of 13 sub-containers, at most 32 to 35. Level 2 took about 6 minutes per build on the CPU.

## Interiors at global positions, against the server arm

In points. a-all20 is the 20 containers; a-5 and d-5 are the same 5 containers.

| Build | Arm | Member B15 / B100 / B400 | Member top 0.1% at 15 / 100 / 400 | New-item B15 / B100 / B400 | New-item top 0.1% at 15 / 100 / 400 |
| --- | --- | --- | --- | --- | --- |
| MONET | a (all 20) | 18.3 / 26.9 / 25.0 | 24.9 / 11.1 / 3.7 | 18.4 / 26.3 / 24.4 | 24.4 / 10.7 / 3.6 |
| | a (5) | 16.4 / 23.6 / 21.7 | 24.3 / 11.1 / 3.5 | 16.7 / 23.4 / 21.5 | 24.0 / 10.6 / 3.4 |
| | **d server (5)** | 16.4 / 21.0 / **27.2** | 21.6 / 10.2 / **4.5** | 18.2 / 20.2 / **26.7** | 22.8 / 9.2 / **4.0** |
| MiniLM | a (all 20) | 15.2 / 15.8 / 14.1 | 23.3 / 7.8 / 2.5 | 15.3 / 15.5 / 14.2 | 23.0 / 7.6 / 2.5 |
| | a (5) | 13.2 / 15.1 / 13.1 | 22.9 / 8.4 / 2.7 | 13.4 / 14.7 / 12.9 | 22.9 / 8.1 / 2.6 |
| | **d server (5)** | 10.8 / 15.8 / **23.1** | 16.6 / 9.0 / **4.5** | 13.5 / 14.9 / **21.7** | 18.8 / 8.3 / **4.0** |

The top-0.1% share at k is bounded by 0.1% of the members divided by k: about 40 rows against 100 or 400 neighbors. Read it as a comparison between arms, not as a level.

- **At 15 neighbors, the global positions are as good as the server arm or better.** MONET member B15 is 16.4 against 16.4; MiniLM is 13.2 against 10.8; new-item top 0.1% at 15 is higher (24.0 against 22.8; 22.9 against 18.8).
- **At 400 neighbors the server arm is better.** MONET B400 is 27.2 against 21.7; MiniLM 23.1 against 13.1, with new items the same. Refining members on their own kNN graph rebuilds the container's larger-scale structure, which the global positions, set by the network, do not hold (I3's falloff, inside one container).
- **New items behave like members in every arm.** The held-out rows score within 1 point of members at global positions. Global positions take new items with no extra work.

## Leaves on the interiors

| Build | Arm | Rule | Median leaf | Largest | Members in leaves > 300 | True 15 in own leaf | Own or adjacent | Leaves per container (median) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MONET | a (all 20) | grid | 2 | 42,574 | 83.9% | 76.3 | 91.9 | 362 |
| | | octree | 27 | 150 | 0.0% | 37.6 | 61.4 | 714 |
| | | centroid | 65 | 299 | 0.0% | 44.0 | 66.4 | 415 |
| | d server (5) | grid | 33 | 582 | 17.3% | 40.5 | 88.0 | 462 |
| | | octree | 34 | 150 | 0.0% | 30.1 | 79.6 | 754 |
| MiniLM | a (all 20) | grid | 2 | 40,765 | 84.6% | 65.8 | 86.2 | 524 |
| | | octree | 25 | 150 | 0.0% | 26.0 | 45.5 | 1,009 |
| | | centroid | 56 | 574 | 0.5% | 34.3 | 49.3 | 635 |
| | d server (5) | grid | 31 | 677 | 16.2% | 32.1 | 79.3 | 547 |
| | | octree | 30 | 150 | 0.0% | 21.5 | 68.3 | 966 |

Centroid leaves do not depend on positions: d's are the same leaves as a's on those 5 (45.3 and 30.8 in own leaf).

- **On global positions, the grid's high same-leaf share is the dense-leaf artifact.** 84% of members sit in a few giant leaves, so most neighbors share one. It is not a usable interior.
- **Centroid leaves are the better adaptive cut on global positions.** No members are in oversized leaves. They keep 44.0% (MONET) and 34.3% (MiniLM) of a member's true 15 in its leaf, against 37.6 and 26.0 for the octree. They need about half the octree's leaves (415 against 714 per container on MONET).
- **The server arm's interior is even before cutting** (17% in grid leaves over 300). Its octree leaves keep more neighbors adjacent (79.6 and 68.3 own or adjacent) than any cut of global positions. That is the 400-neighbor advantage again.

## What a client downloads

| Step | MONET (768-d) | MiniLM (384-d) |
| --- | --- | --- |
| 1. Level 1: 158 container means (float16) + boxes | 246 KB | 125 KB |
| 2. Level 2 of one level-1 container: about 13 sub-means | 20 KB | 10 KB |
| 3. Open one level-2 container: its layer centroids' pq32 codes (32 B) + positions (12 B) + float16 vectors | 1,580 B per centroid; median 2.7 MB (1,695 centroids), max 8.1 MB | 812 B per centroid; median 3.4 MB (4,186 centroids), max 21.9 MB |

Opening a container costs a few MB, against the whole client file (47 to 93 MB). With global positions and centroid leaves, the client needs nothing else to show the container's interior and place new items in it.

## Resources

- **CPU:** about 16 core-hours (level 2: 12 min; member gather; 5 server refinements per build; two scoring passes).
- **GPU:** none.
- **Storage:** 1.8 GiB (member vectors of the 40 containers as float16, interiors).
