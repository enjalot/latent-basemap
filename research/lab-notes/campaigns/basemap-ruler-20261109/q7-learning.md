# Q7: evenness on the ruler, and F4's interior test again

**Why.**
- F4 measured a tie between members' net3 positions and a fresh per-container UMAP, scored with the dev queries that fall in each container.
- Hunt-lab measured net3-like positions 4.4 to 4.8 points behind on British Library and far clumpier: 72% of images in leaves over 300, against 6%.
- The ruler had no evenness measure.

**Setup.** F4's 20 e-means containers at the 150 level per dataset; OpenAlex 3,617 to 46,048 members, MONET 10,907 to 77,647.

Interiors:
- fresh 3D UMAP of the members (cuML, cosine, 15 neighbors), seeds 42, 43 and 44, at `min_dist` 0.1 and 0.5;
- members' net3 positions with exact lookup;
- members' `UC_W2048_D3` positions.

Two scores, among members only:
- **Queries.** F4's rule: the dev queries that fall in the container (OpenAlex 525, MONET 602). B15 is the share of the true 15 among the map's 15; top 0.1% is the share of the map's 15 inside the true top 0.1% of members.
- **Members.** Hunt-lab's rule: 1,000 sampled members per container as queries; the share of each one's true 15 nearest (exact cosine among the other members) among its 15 nearest in 3D.

Evenness uses hunt-lab's leaf rule: the smallest uniform grid over the container's box whose mean occupied leaf holds at most 74 members. It reports the share of members in leaves of more than 300 and the largest leaf (median and maximum over containers).

Intervals are paired against the fresh UMAP at seed 42, `min_dist` 0.1: over queries for query scores, over containers for member scores.

## OpenAlex

| Interior | Query B15 | Query top 0.1% | Topic retention | Member score | Members in leaves > 300 | Largest leaf, median / max |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Fresh UMAP, md 0.1, seeds 42 / 43 / 44 | 17.3 / 16.7 / 17.0 | 23.4 / 22.8 / 23.3 | 76.9 / 78.8 / 80.3 | 19.7 / 19.8 / 19.7 | 8.8 / 7.7 / 8.8% | 403–462 / 1,082 |
| Fresh UMAP, md 0.5, three seeds | 11.4–11.8 | 15.7–16.7 | 73.1–76.9 | 14.5 | 1.5–1.8% | 257–266 / 737 |
| **net3 positions** | **17.3** (+0.1 [−1.3, +1.4]) | **24.5** (+1.1 [−0.6, +2.8]) | **83.7** | **16.9** (−2.9 [−4.6, −1.8]) | **76.3%** | 6,309 / 13,167 |
| `UC_W2048_D3` | 6.7 | 10.3 | 71.2 | 6.4 (−13.3) | 79.6% | 8,425 / 14,952 |

## MONET

| Interior | Query B15 | Query top 0.1% | Member score | Members in leaves > 300 | Largest leaf, median / max |
| --- | ---: | ---: | ---: | ---: | --- |
| Fresh UMAP, md 0.1, seeds 42 / 43 / 44 | 20.2 / 19.8 / 20.0 | 30.9 / 30.8 / 30.7 | 22.7 / 22.9 / 22.8 | 16.2 / 14.9 / 15.4% | 479–540 / 1,081 |
| Fresh UMAP, md 0.5, three seeds | 17.7–18.6 | 28.0–28.9 | 20.9–21.1 | 3.6–4.4% | 333–341 / 840 |
| **net3 positions** | **21.2** (+0.9 [−0.4, +2.2]) | **32.7** (+1.8 [+0.2, +3.5]) | **21.5** (−1.2 [−2.0, −0.4]) | **82.0%** | 7,385 / 18,715 |
| `UC_W2048_D3` | 10.4 | 17.9 | 10.4 (−12.4) | 84.5% | 8,810 / 23,587 |

**What it shows.**
- **F4's tie and hunt-lab's gap are both right; they score different points.**
  - Scored by **queries entering the world** (F4's rule), net3 positions tie or beat a fresh UMAP on both datasets, across three UMAP seeds. The seed spread on queries is 0.6 points, and net3 is above every seed.
  - Scored by **members already in the container** (hunt-lab's rule), a fresh UMAP is ahead by 2.9 points on OpenAlex [1.8, 4.6] and 1.2 on MONET [0.4, 2.0]. That is the same direction as hunt-lab's 4.4 to 4.8 on BL, and smaller.
  - A fresh UMAP fits its own members better than it places a new point (cuML's transform). net3 places members and queries by the same rule, so it does not have that asymmetry.
- **net3 positions are very clumpy at the leaf grid.** 76% (OpenAlex) and 82% (MONET) of members sit in leaves of more than 300, against 8 to 16% for a fresh UMAP. The largest leaf is in the thousands.
  - This matches hunt-lab's 72% against 6%. The ruler's neighbor scores do not see it, because they compare ranks, not density.
  - For a world drawn as leaves, net3 positions need an evenness step: equal-mass blending, a seeded refinement (Q6), or centroid leaves (Q9).
- **`min_dist` 0.5 trades neighbors for evenness.** A fresh UMAP with `min_dist` 0.5 has 1.5 to 4% of members in leaves over 300. It loses 5 points (OpenAlex) or 1.7 to 2.5 (MONET) of every neighbor score against `min_dist` 0.1.
- **Fresh UMAP seeds barely matter here.** Seeds 43 and 44 differ from 42 by at most 0.6 on any query score and 0.1 on member scores.

**Cost.**
- GPU: 120 cuML UMAPs per dataset in 11 s (OpenAlex) and about 30 s (MONET) of fit time, plus loading.
- CPU: about 1 core-hour for scoring.
- Storage: about 1 GB.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/q7/{openalex,monet}/`: `umap-c*-s*-md*.npz` and `q7.json`.
- Code: `experiments/ruler_20261109/q7.py`.
