# F4: containers on the ruler (OpenAlex and MONET, 4M references)

Written for the `latent-hunt-lab` two-level world. It measures, at ruler scale, three things the prototypes chose by eye on 1.08M British Library images: which containers keep neighbors together, what a second home buys, and whether a fresh interior layout beats positions the global design already has. No prototype code or data was touched.

**Setup.**
- **Data.**
  - OpenAlex: the first 4M L0 references (`proj_8m`) and the 4,096 L0 dev queries.
  - MONET: the 4M R1 clean references and the 4,096 R1 dev queries.
- **Truth.** Per query, its exact 15 nearest references and its exact top 0.1% (the 4,000 nearest), computed on the GPU in float32.
- **Score.** The share of that truth that lands in the query's own container. With two homes, a reference counts if either of its homes is the query's container.
- **e-means.** Spherical, 5 epochs, fitted on each dataset's 2M training rows. References and queries take their nearest centroid.
- **The tree.**
  - OpenAlex uses D3's bottom-up tree: the 512 and 8,192 levels as built, while 2,048 and 150 come from mass-weighted Lloyd of the 8,192 and 512 nodes.
  - MONET uses the same recipe, built on E3's 262K centroids.
  - A point's container is its nearest leaf's ancestor.
- **Leiden over points.**
  - cuGraph on the GPU (installed in an hour in its own env), on the exact, similarity-weighted 15-neighbor graph of the 4M references.
  - The resolution was searched until the balanced count was within 15% of each target. Two seeds at the chosen resolution.
- **Leiden over centroids.**
  - The 8,192 (one per 500 references) or 800 (one per 5,000) e-means centroids, with an exact 15-neighbor graph among them weighted by similarity.
  - Leiden CPM (leidenalg) with each centroid's reference mass as its node size.
  - A point's container is its centroid's. Two seeds, each refitting the centroids too.
- **Balancing** (both Leiden arms).
  - Dwarfs smaller than 0.3 × the mean size are dissolved into the nearest remaining container, then giants larger than 2.5 × the median are split by spherical k-means into ceil(size / 1.5 median) parts.
  - This is a deviation from hunt-lab's order (split against the median first). On OpenAlex, Leiden returns many tiny communities (median size 39 at low resolution), and against that median every real community counted as a giant.
- **Where a query goes, for point-level Leiden**, which has no centroids:
  - The nearest container mean, which a client can compute.
  - The majority container of its exact 15 nearest references (rows marked "q15"), which needs the full index.

## Which containers keep neighbors together

Share of each query's true 15 nearest in its own container (one home / two homes). Leiden rows are the mean of two seeds; the seed spread is at most 1.0 point.

**OpenAlex**

| Method | 150 | 512 | 2,048 | 8,192 |
| --- | --- | --- | --- | --- |
| e-means | 63.6 / 79.1 | 58.7 / 73.9 | 54.2 / 69.3 | 48.1 / 62.2 |
| tree | 70.1 / 80.9 | 64.4 / 76.0 | 57.3 / 69.2 | 49.8 / 62.9 |
| Leiden, points, query by container mean | 57.5 / 79.3 | 55.5 / 75.4 | 53.1 / 70.6 | 49.9 / 64.5 |
| Leiden, points, query by its exact 15 (q15) | 77.0 / 85.8 | 72.6 / 81.6 | 66.9 / 76.4 | 59.3 / 69.2 |
| **Leiden over 8,192 centroids** | **71.6 / 82.4** | **64.9 / 76.6** | 55.6 / 67.9 | |
| Leiden over 800 centroids | 66.4 / 78.8 | 58.6 / 73.0 | | |

**MONET**

| Method | 150 | 512 | 2,048 | 8,192 |
| --- | --- | --- | --- | --- |
| e-means | 81.9 / 91.3 | 80.7 / 90.6 | 76.0 / 87.1 | 66.9 / 80.9 |
| tree | 85.2 / 92.1 | 80.9 / 89.4 | 73.7 / 83.7 | 63.7 / 76.8 |
| Leiden, points, query by container mean | 75.3 / 91.4 | 74.8 / 89.8 | 72.3 / 87.1 | 65.3 / 81.0 |
| Leiden, points, q15 | 90.1 / 95.1 | 86.6 / 92.9 | 82.1 / 89.7 | 73.4 / 83.0 |
| **Leiden over 8,192 centroids** | **87.8 / 93.8** | **83.5 / 91.2** | 75.2 / 84.8 | |
| Leiden over 800 centroids | 85.6 / 92.5 | 81.2 / 90.2 | | |

**Share of the true top 0.1% in the query's container** (one home). It is capped by size: a 450-member container cannot hold a query's 4,000 nearest.

| Method | OpenAlex 150 / 512 / 2,048 / 8,192 | MONET 150 / 512 / 2,048 / 8,192 |
| --- | --- | --- |
| e-means | 44.3 / 33.5 / 19.8 / 8.5 | 67.5 / 61.0 / 38.0 / 14.2 |
| tree | 37.4 / 26.6 / 16.2 / 8.1 | 63.8 / 53.2 / 33.3 / 14.0 |
| Leiden, points, by mean | 39.7 / 28.8 / 17.8 / 7.5 | 67.0 / 57.6 / 35.5 / 12.1 |
| Leiden over 8,192 centroids | 42.8 / 30.9 / 16.4 | 68.7 / 56.8 / 30.9 |
| Leiden over 800 centroids | 43.8 / 32.0 | 70.9 / 60.5 |

**Sizes at the 150 level** (median, largest, Gini):

| Method | OpenAlex | MONET |
| --- | --- | --- |
| e-means | 26,566, 46,048, 0.15 | 26,015, 77,647, 0.20 |
| tree | 24,246, 76,307, 0.33 | 24,192, 91,105, 0.33 |
| Leiden, points | 24,357, 57,320, 0.26 | 25,952, 64,787, 0.27 |
| Leiden over 8,192 centroids | 28,707, 60,126, 0.22 | 24,490, 59,333, 0.27 |

**OpenAlex field / subfield purity at 150** (share of labeled references whose label is their container's majority). e-means 51.3 / 24.5 (hunt-lab measured 51.2 at 24.26M), tree 49.4 / 22.6, Leiden over points 50.5 / 23.8, Leiden over centroids 50.6 / 24.1. At 8,192, every method reaches 62 to 63 / 44 to 46.

**What this says.**
- **At 100 to 500 containers, Leiden over centroids is the best method a client can use.**
  - At 150 it beats e-means on the nearest 15 by 8.0 points on OpenAlex and 5.9 on MONET, with seed spreads of 0.1 and 0.2.
  - It costs 1.5 points of top-0.1% share on OpenAlex and gains 1.2 on MONET.
  - It needs a graph over 8,192 centroids, not 4M points (seconds on CPU), so it scales with the centroid count.
- **How much of point-level Leiden's lead it keeps.** Taking q15's lead over e-means as the full lead:
  - At 150: 60% on OpenAlex (8.0 of 13.4) and 72% on MONET (5.9 of 8.2).
  - At 512: 45% and 47%.
  - Placed the way a client would place it (container mean), point-level Leiden has no lead at all. It trails e-means by 6.1 and 6.6 points, because its containers are graph communities with no simple shape in the vector space.
  - So the hunt-lab result (Leiden 75.0% against e-means 68.1% on BL) holds for points already in the graph, not for new points entering the world.
- **Coarse centroids are nearly enough.** At one centroid per 5,000 references (800), the lead over e-means at 150 is 2.8 on OpenAlex and 3.7 on MONET, and the top-0.1% share is the best of any method.
- **The tree keeps close neighbors, not broad ones.** It is above e-means on the nearest 15 at 150 and 512 and below it on the top 0.1% everywhere. Its sizes are the least even (Gini 0.33).
- **Above 2,000 containers the methods converge,** and e-means is as good as or better than Leiden over centroids.

## What a second home buys

Listing every point also in its second-nearest container (doubling total membership) raises the share of the true 15 nearest by:
- 14 to 16 points for e-means on OpenAlex at 150 to 8,192 (63.6 → 79.1 at 150);
- 9 to 14 points on MONET;
- about 11 points for Leiden over centroids at 150 on OpenAlex (71.6 → 82.4) and 6 on MONET.

The second home gains most where containers cut through dense regions. It narrows the gap between methods: at 150 with two homes, e-means, the tree and Leiden over centroids are within 3.3 points on OpenAlex and 2.5 on MONET. Membership growth was not varied: every point got a second home, so total membership is exactly 2×.

## What to draw inside

20 e-means containers at the 150 level, evenly spaced in size (OpenAlex 3,617 to 46,048 members; MONET 10,907 to 77,647). Among members only, with the queries that fall in each container (OpenAlex 525 queries, MONET 602):
- the true 15 and top 0.1% are taken by exact cosine among the members;
- a map's 15 are the members nearest the query in that interior;
- topic retention is the map's 15-vote topic accuracy over the embedding's own (OpenAlex only).

| Interior | OpenAlex B15 | top 0.1% | topic retention | MONET B15 | top 0.1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh 3D UMAP of the members (cuML, cosine, 15 neighbors, min_dist 0.1) | 17.2 | 23.4 | 80.3 | 20.4 | 31.3 |
| **Members' net3 positions, exact lookup** | **17.3** | **24.5** | **83.7** | **21.2** | **32.7** |
| Members' `UC_W2048_D3` positions | 6.7 | 10.3 | 71.2 | 10.4 | 17.9 |

Paired differences against the fresh UMAP, with 95% intervals over queries:

| Interior | OpenAlex B15 | OpenAlex top 0.1% | OpenAlex topic retention | MONET B15 | MONET top 0.1% |
| --- | --- | --- | --- | --- | --- |
| net3 | +0.1 [−1.3, +1.5] | +1.1 [−0.6, +2.9] | +3.4 [−3.3, +10.6] | +0.8 [−0.6, +2.1] | +1.5 [−0.3, +3.2] |
| `UC_W2048_D3` | −10.5 [−11.9, −9.1] | −13.1 [−14.9, −11.3] | −9.1 [−16.2, −2.0] | −10.0 [−11.4, −8.5] | −13.4 [−15.3, −11.6] |

- **A fresh interior does not beat the positions the global design already has.** net3 positions (the network plus the e-means centroid layer, references placed exactly) match a per-container UMAP on both datasets. Every difference is within its interval of zero, and every point estimate favors net3.
- **The network alone is far worse inside a container.** It is about 10 points down on B15 and 13 on top 0.1%. The interior detail comes from the centroid layer.
- **For the prototypes,** a container's interior can be the global net3 coordinates of its members, rescaled. That keeps one coordinate system for the whole world, at no measured cost in neighbor quality.
- **Caveats.**
  - One UMAP seed and one `min_dist`.
  - The comparison is in 3D coordinates only: blending toward equal mass, as the grid prototype does, was not tested.
  - The UMAP sees only the container's members, while net3 positions come from the whole collection, so neighbors across a container's edge are not part of this test.

## Scale

The largest OpenAlex population the rules allow is 18,273,679 rows: `proj_8m`, the universality clean references and F3's free training rows, with protected and held-out rows removed. Assigned to the 150 e-means containers (fitted on 2M training rows):
- median 121,266 members, largest 210,155, smallest 16,264;
- 90th percentile 161,638, Gini 0.15;
- assignment took 63 GPU-seconds.

That is 4.6 times the 26,566 median at 4M. Hunt-lab's estimate for two comfortable levels is about 1.67M items in all, about 11K per container. A third level is needed:
- above about 2M items at 150 containers,
- or about 5 to 6 million at the 512 level, where the median at 4M is 7,658.

MONET at full population (69.7M clean references) is queue item Q4. Hunt-lab's own assignment of 104M MONET rows to 150 centroids gave a median of 654,903.

## Cost

- **GPU:** about 1.1 GPU-stage hours.
  - Prep was 16 minutes per dataset, nearly all the exact 15-neighbor graph of 4M references.
  - Leiden: 6 minutes on OpenAlex and 3 on MONET.
  - Evaluation 3 minutes, UMAP under a minute, scale 1 minute.
  - About 12 minutes went to five failed starts:
    - a read-only memmap;
    - out-of-memory in the giant split;
    - a stage that took GPU memory before taking the lease;
    - a lease handover before the previous holder freed its memory;
    - an evaluation started without a lease.
- **CPU:** about 3 core-hours.
- **Storage:** about 2 GB.

**Assets.**
- Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/f/f4/{openalex,monet}/`: truth, graph, centroid sets, `tree.npz`, `leiden*.npz` and `leiden.json`, `evaluate.json`, `interiors/`, and `scale.json` (OpenAlex).
- MONET's first Leiden run, under hunt-lab's median-first rule, is kept as `v1-median-rule-*`.
- Code: `experiments/ruler_20261109/f4.py`, `f4_monet.sh`, `f4_leiden2.sh`.
