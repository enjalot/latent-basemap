# S5b: containers and sub-containers on the OpenAlex map (preparation only)

Code: `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/s5b.py`. It imports E3's `regroup_c18.py` and `regroup.py` read-only, from `gsv:~/code/latent-hunt-lab-tiles/pipeline/cluster/` on branch `tiles-20261122`, with bytecode writes off; that repository was not modified. Outputs: `gsv:/data2/latent-basemap-research/openalex-search-20261122/s5b/`. Run 2026-11-22 6:09 to 6:31 PM Eastern, CPU only (about 3.6 core-hours, 3.0 of them on the micro-cells).

## Recipe (E3's, applied to OpenAlex)

- **Nodes:** the 2^20 finest centroids the rows are placed around, at their chain world positions, with mass = rows per centroid (7 are empty).
- **Micro-cells:** 16,384, by mass-weighted 3D k-means on the nodes (E3's M16K rule; 879 works per cell, median).
- **Level 1, about 150 containers.** Two cuts:
  - **L-skel-cos p1 q0:** Leiden CPM on the micro-cells' 3D 15-NN skeleton with cosine weights between cell mean vectors, then map-aware balance (dwarfs merge into neighbours, giants split by 3D k-means). E3's recommendation. **152 containers.**
  - **D-map-bal:** 3D k-means with the same balance. E3's alternative. **139 containers.**
- **Level 2, about 2,000:** mass-weighted 3D k-means of the 2^20 nodes inside each container, max(2, round(2,000 × mass / N)) each. 2,003 and 2,002 sub-containers.

The node graph is over micro-cells because E3 found a 15-neighbour 3D graph over raw fine centroids disconnected.

## E3's measures

- true-15 / true-32: share of a development query's exact 15 / 32 nearest works in its own container. The query's container is that of its nearest 2^20 centroid, because queries are not rows of the map.
- home: share of works whose nearest container centre is their own.
- fill, one piece and wrap: from `regroup.shape` on each container's works in the unit frame.

| Cut | k | true-15 | true-32 | home | fill median | one piece | wrap | size min / median / max | Gini |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| L-skel-cos p1 q0 | 152 | 76.6 | 74.3 | 93.3 | 4.16% | 19.1% | 2.42 | 23.7K / 108K / 279K | 0.253 |
| D-map-bal | 139 | 76.9 | 74.7 | 97.8 | 4.12% | 11.5% | 2.75 | 38.5K / 121K / 273K | 0.216 |
| L-skel-cos → level 2 k-means | 2,003 | 64.8 | 61.4 | 97.5 | 2.11% | 6.9% | 3.71 | 130 / 8.5K / 45K | 0.367 |
| D-map-bal → level 2 k-means | 2,002 | 64.6 | 61.3 | 97.6 | 2.08% | 6.9% | 3.74 | 59 / 8.2K / 45K | 0.382 |

- **The two level-1 cuts are close.** D-map-bal has better home and balance; L-skel-cos has more one-piece shells. The same trade-off E3 found on MONET.
- **Neighbours are less contained than on MONET**: true-15 77 against MONET's 88 to 89 at k ≈ 150.
  - Text neighbourhoods are spread wider on this map; the wider score falls from 95.4 at 15 neighbours to 42.7 at 2,000.
  - Queries enter through their nearest centroid, not through their own position. Both effects lower the number.
- **Shapes are poorer than MONET's:** one piece 11 to 19% against 46 to 50%. The OpenAlex chain map is a thin, folded shell (only 841 of 32³ voxels are occupied; S5), so containers cut in 3D wrap around it.
- **Smallest sub-containers have 59 to 130 works.** E3's advice holds: add a minimum-size merge before building a world.

## What the containers contain (labels only, no language-model calls)

Per container: shares by field, subfield and topic, the majority at each level and its share, year spread (p10 / median / p90) and size. Files: `s5b/<cut>.labels.json`.

**Sign rule:**
- the majority topic if it holds at least 50%;
- otherwise the majority subfield if it holds at least 50%;
- otherwise the two or three largest subfields holding at least 15% each.

| Cut | sign from topic | from one subfield (≥ 50%) | from the largest subfields |
| --- | ---: | ---: | ---: |
| level 1, L-skel-cos | 0 | 7 | 145 |
| level 2, L-skel-cos | 144 | 286 | 1,573 |

Examples, level 1 (L-skel-cos):
- Where one subfield dominates:
  - 133 "Astronomy and Astrophysics": 54K works, top topic solar and space plasma at 24%.
  - 75 "Nuclear and High Energy Physics".
  - 138 "Plant Science".
- Mixed containers:
  - 3 "Sociology and Political Science / Political Science and International Relations".
  - 145 "Music": the largest subfield only, under 50%.
  - 65 "Surgery": the largest subfield; top topic H. pylori gastroenterology at 7%.
- Level 2 reads finer:
  - "Civil and Structural Engineering" (51% of its works).
  - "Mechanical Engineering / Control and Systems Engineering".
  - "Aerospace Engineering / Astronomy and Astrophysics".

## How labels and clusters agree

| | Level 1, L-skel-cos (152) | Level 1, D-map-bal (139) | Level 2 (2,003) |
| --- | --- | --- | --- |
| Containers that are mostly (≥ 50%) one field | 75 | 69 | 1,211 |
| Median majority-field share | 0.50 | 0.50 | 0.57 |
| Containers mostly one subfield / one topic | 7 / 0 | 7 / 0 | 429 / 144 |
| Subfields mostly inside one container | 35 of 245 | 39 | 3 |
| Topics mostly inside one container | 1,635 of 4,478 | 1,658 | 508 |
| Containers needed for 80% of a field / subfield / topic (median) | 23.5 / 15 / 8 | 23 / 15 / 8 | 200 / 103 / 41 |
| Adjusted mutual information, field / subfield / topic | 0.29 / 0.35 / 0.42 | 0.30 / 0.35 / 0.42 | 0.26 / 0.35 / 0.44 |

- **Fields are not regions of this map.** Half the containers are mostly one field, but every field is spread over many containers. The most split need 35 to 37 containers for 80% of their works: Decision Sciences, Engineering, Health Professions, Medicine, Environmental Science. The largest single container holds 5 to 23% of each.
- **Topics are the label level that clusters best:** 37% of topics sit mostly inside one level-1 container. The clusters agree more with topics than with fields (AMI 0.42 against 0.29).
- For signs this means: fields make a colour, not a boundary. A container's sign is a short list of subfields far more often than a single name.

## Stored for search

- Per-row container ids: `s5b/l1-<cut>.rows.npy` and `l2-<cut>.rows.npy`.
- Per-level label JSONs: `s5b/<cut>.labels.json`.
- Columns `container` and `subcontainer` (L-skel-cos) added to the Lance table; see S5.
