# D3: a three-level centroid tree for routing and level of detail (OpenAlex)

**Question.** Can one centroid tree route unseen points to their leaf and give a viewer meaningful coarse levels?

**Setup.** Both trees are fitted on C1's 2M OpenAlex training rows (unit, 768-d), with levels of about 2^9, 2^13 and 2^18.
- **Top-down.** e-means (spherical, 5 epochs) to 512. Then, inside each cell, e-means to its mass share of 8,192. Then, inside each of those cells, its share of 262,144. A cell with a share of one keeps its mean direction.
- **Bottom-up.** D1's emeans-5 262K centroids are the leaves, weighted by training mass. Weighted spherical Lloyd (25 iterations) groups them into 8,192, then those into 512.
- **Evaluation** on the first 4M `proj_8m` references (unseen) and the 4,096 dev queries:
  - **Routing:** greedy descent keeps the top-b cells at each level, searches only their children, and takes the best leaf. It is scored against flat search over all leaves.
  - **Purity:** the share of labeled references whose topic or field matches their cell's majority.
  - **Top-1% share:** for each query, the share of its true top 1% that falls in its own cell, using the L0 thresholds at 4M.

**Routing: agreement with flat nearest-leaf search** (4M references; queries within 1.3 points):

| Tree | Beam 1 | Beam 4 | Beam 16 |
| --- | ---: | ---: | ---: |
| top-down | 55.4% | 88.9% | 98.4% |
| bottom-up | 46.3% | 82.0% | 96.4% |

The September cluster tree had 93.9% and 86.3%, on a different tree and corpus, so it is a rough reference only. Each beam takes 50 to 67 GPU seconds for 4M points.

**Level of detail** (4M references):

| Tree | Level | Cells | Median refs per cell | Topic purity | Field purity | Query's true top 1% in its own cell |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| top-down | 1 | 512 | 7,600 | 13.6% | 54.6% | 10.7% |
| top-down | 2 | 8,192 | 464 | 32.5% | 61.7% | 1.2% |
| top-down | 3 | 262,144 | 11 | 44.1% | 67.5% | 0.08% |
| bottom-up | 1 | 512 | 7,137 | 12.8% | 53.8% | 9.9% |
| bottom-up | 2 | 8,192 | 447 | 33.4% | 61.7% | 1.4% |
| bottom-up | 3 | 262,141 | 11 | 45.2% | 68.0% | 0.09% |

A cell at level 1 holds about 0.2% of the references, and a true top 1% is 40,000 references. So even a perfect cell could hold at most about a fifth of it.

**What changed our understanding.**
- **Greedy descent with a narrow beam is not a router.** Beam 1 reaches the right leaf only about half the time. It takes beam 16 to get above 96%. Top-down beats bottom-up at every beam, because its children are fitted inside their parent's cell, so the parent boundaries match the leaves. Since flat search over 262K leaves costs only seconds on a GPU, the tree is not needed for routing at this size.
- **The levels look like fields, not topics.** Field purity is 54% at 512 cells and reaches 68% at the leaves. Topic purity stays under half even at 11 references per cell. One mark per cell at level 1 or 2 would show broad fields.
- **A point's semantic neighborhood spreads over many cells at every level.** Under 11% of a query's true top 1% shares even its 512-way cell. A viewer that loads detail cell by cell will need neighboring cells, not just the point's own.
- **The two builds differ by under 1 point of purity.** Bottom-up costs nothing beyond the flat fit (seconds), so it is the cheap choice when routing is done flat.

**Cost.** Top-down took 66 GPU seconds to build. Bottom-up took seconds, on top of D1's 23-second flat fit. Evaluation took about 5 GPU minutes per tree. The first bottom-up attempt ran out of GPU memory in the flat search (an 8 GB score block) and was rerun with blocks capped at 1 GiB.

**Assets.**
- Records: `gsv:/data2/latent-basemap-research/ruler-20261109/d/d3-{top-down,bottom-up}/d3.json`.
- Trees (centroids at three levels and parent maps): `gsv:/data/latent-basemap/ruler-20261109-overflow/d/d3-*/tree.npz`. They were saved there because /data2 was under its floor.
- Code: `experiments/ruler_20261109/d3.py`.
