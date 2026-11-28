# Q6: seeded refinement of interiors at scale

**Why.** The hunt-lab follow-up found, on 7K-member British Library containers and CPU only, that 200 epochs of a UMAP seeded at the global positions match a fresh UMAP, remove clumping and keep the global orientation. It never placed a new point.

**Setup.**
- **Containers.**
  - F4's 20 e-means containers per dataset at the 150 level (4M references; OpenAlex 3.6K to 46K members, MONET 11K to 78K).
  - Five large containers from the largest allowed population, spanning sizes: OpenAlex 100,426 to 210,155 members (18.27M); MONET 100,607 to 368,845 (19M).
  - Large containers' members were placed here with exact lookup at net3 positions.
- **Interiors** of the same members:
  - **net3**: members' net3 positions.
  - **fresh**: a 3D UMAP of the members (cuML, cosine, 15 neighbors, `min_dist` 0.1, seed 42); F4's own for the 4M containers.
  - **refine-E**: umap-learn 0.5.12 started at the net3 positions, members only, `min_dist` 0.1, E = 20, 50 or 200 epochs, on the members' exact 15-NN graph.
    - Deviation: cuML 25.02 rejects an initial embedding, so this runs on the CPU, as hunt-lab's did.
  - **centroids**: refine only the container's centroids (those that are some member's nearest), 200 epochs from their net3 positions. Then place members and queries with `micro_source10` against their 15 nearest refined centroids. Queries are placed after refinement.
- **New points.**
  - In refine-E, the dev queries are placed at the similarity-weighted mean of their 15 nearest members' refined coordinates (UMAP's own initialization for new points). umap-learn cannot transform with a precomputed graph.
  - Fresh interiors use cuML's transform, as in F4.
- **Scores.** F4's query scores (B15, top 0.1%, OpenAlex topic retention), Q7's member score and evenness, and axis agreement: the mean Spearman correlation, axis by axis, with net3 (1 = same orientation).

## OpenAlex

| Interior | Member score | Query B15 | Query top 0.1% | Topic retention | Members in leaves > 300 | Largest leaf | Axis agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4M containers (20)** | | | | | | | |
| net3 | 16.9 | 17.3 | 24.5 | 83.7 | 76.3% | 13,167 | 1 |
| fresh | 19.8 | 17.2 | 23.4 | 80.3 | 8.4% | 944 | 0.08 |
| refine 20 | 15.2 | 13.9 | 18.6 | 73.9 | 8.2% | 750 | 0.64 |
| refine 50 | 18.4 | 15.5 | 20.3 | 74.2 | 6.9% | 793 | 0.58 |
| **refine 200** | **21.3** | 16.8 | 22.1 | 74.2 | **6.7%** | 534 | 0.52 |
| **centroids** | 17.8 | **19.3** | **27.9** | **85.2** | 30.9% | 1,574 | 0.62 |
| **Large containers (5, 100K–210K)** | | | | | | | |
| net3 | 12.0 | 11.5 | 36.4 | | 75.6% | 12,898 | 1 |
| fresh | 13.7 | 10.4 | 23.9 | | 71.3% | 13,130 | 0.07 |
| refine 200 | **14.9** | **12.0** | 26.0 | | 18.9% | 1,090 | 0.58 |
| centroids | 12.5 | 11.9 | **37.8** | | 48.8% | 6,716 | 0.73 |

## MONET

| Interior | Member score | Query B15 | Query top 0.1% | Members in leaves > 300 | Largest leaf | Axis agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4M containers (20)** | | | | | | |
| net3 | 21.5 | 21.2 | 32.7 | 82.0% | 18,715 | 1 |
| fresh | 22.8 | 20.4 | 31.3 | 16.4% | 1,005 | 0.00 |
| refine 20 | 19.3 | 18.9 | 29.3 | 14.0% | 803 | 0.75 |
| refine 50 | 22.5 | 20.4 | 31.1 | 13.7% | 837 | 0.71 |
| **refine 200** | **25.3** | 22.2 | 32.8 | **12.3%** | 876 | 0.67 |
| **centroids** | 22.5 | **22.7** | **34.5** | 35.4% | 1,881 | 0.62 |
| **Large containers (5, 101K–369K)** | | | | | | |
| net3 | 16.2 | 17.0 | **60.5** | 84.8% | 20,377 | 1 |
| fresh | 19.6 | 17.5 | 54.7 | 37.5% | 3,257 | −0.06 |
| refine 200 | **22.2** | **21.3** | 60.0 | 30.4% | 1,422 | 0.68 |
| centroids | 17.3 | 18.0 | 60.4 | 60.8% | 5,285 | 0.61 |

**What it shows.**
- **200 seeded epochs beat a fresh UMAP for members already in the container,** at every size and on both datasets.
  - Member score is 21.3 against 19.8 (OpenAlex 4M) and 25.3 against 22.8 (MONET 4M).
  - It is as even or more (7 to 12% in leaves over 300 at 4M, against 8 to 16%), and it keeps more than half of the global orientation (axis agreement 0.52 to 0.68).
  - This confirms hunt-lab's BL result at ruler scale, and goes further: on the ruler, refinement is ahead, not just level.
  - 20 epochs are not enough: they clear the clumping but lose 2 to 5 points of neighbors. 50 epochs are about level with fresh.
- **At 100K to 370K members, a fresh UMAP is clumpy too** (37 to 71% in leaves over 300, cuML at these sizes). The refined interior stays the evenest of the three and the best on members.
- **New points do not fit a refined interior well, on OpenAlex.**
  - With the neighbor-mean rule, queries in the 4M refined interiors trail net3 by 0.5 to 3.4 points of B15 and 2.4 to 5.9 of top 0.1%. Topic retention falls from 83.7 to 74.2.
  - In the large containers, the 200-epoch interior is level on B15 (12.0 against 11.5) but 10 points down on top 0.1%.
  - On MONET, queries in the 200-epoch interior match or beat net3 (B15 22.2 against 21.2).
  - A better placement rule for new points (a short optimization, as UMAP's transform does) might close the OpenAlex gap. That is untested.
- **Refining only the centroids is the best interior for new points.**
  - Queries placed with `micro_source10` against the refined centroids score highest on OpenAlex at 4M: B15 19.3, top 0.1% 27.9, topic retention 85.2, all above net3. On MONET it is level with or above net3 on queries.
  - It costs member score (17.8 against 21.3 for refine 200) and evenness (31 to 35% in leaves over 300, more at large sizes).
  - It is the only variant where new points use the same rule as members.
  - It refines thousands of centroids instead of a container's 100K-plus members (4 to 6 s per 4M container).
- **For hunt-lab.**
  - If the interior is for flying among existing items: refine for 200 epochs from the global positions.
  - If new items must land in it: refine the container's centroids and place everything against them. Accept some clumping, or add an evenness step on top.
  - Both keep enough of the global orientation (0.5 to 0.7) that entering a container does not turn the world around.

**Cost.**
- CPU, about 2 core-hours:
  - refinements 1 to 30 s each on 8 threads with the precomputed graph;
  - centroid refinements 4 to 15 s;
  - scoring.
- GPU, about 10 minutes:
  - the large containers' population assignment, member searches and placement;
  - exact member graphs;
  - fresh UMAPs.
- One out-of-memory restart on a 4,096 × 210K member-graph block, fixed with 1,024-row blocks.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/q6/{openalex,monet}/`:
  - `big-c*.npz` (large containers' members, nearest centroids, net3 positions);
  - `knn-*.npz`, `fresh-*.npz`, `refine{20,50,200}-*.npz`, `centroids-*.npz`;
  - `q6.json`.
- Code: `experiments/ruler_20261109/q6.py`.
