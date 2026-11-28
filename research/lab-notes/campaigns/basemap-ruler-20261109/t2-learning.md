# T2: the 6M study — training rows for centroids and for the network

**Why.** F3 and Q2 were blocked by OpenAlex's row count. Part F's networks were not trained alike (OpenAlex `UC_W2048_D3` on 4M rows, MiniLM on 2M), so MiniLM's weak network could be the rows or the space. T2 runs one recipe at one size on both spaces. It replaces F3 and Q2.

**Rows.** 2M is the first 2M of the 6M, so the sizes nest.
- **OpenAlex.** The first 6M of F3's permutation, which F3's manifest checks against every role. The universality clean references stay unused.
  - 1,999,274 of the 6M were training rows of `UC_W2048_D3`, as were 665,692 of the first 2M.
  - 1,161,603 of the 6M are benchmark `train_2m` rows.
- **MiniLM.** roles-v5 `train_2m` (in its own order, so F5's fits are the 2M arm), then 4M fresh rows.
  - The fresh rows are a seeded per-source draw, a third from each corpus, from rows that are eligible, in no roles-v5 role, and in no dev/test query component and no proj_8m/ref_heldout component.
  - All checks are zero. The nesting kept clean, so the 2M arm was not refit.
  - The manifest is `g/t2/minilm/manifest.json`.
- **References and queries.** Each space's Part F instrument: OpenAlex L0 (benchmark proj_8m, labels), MiniLM F5/Q5 (roles-v5 proj_8m). Tiers are 1M, 2M, 4M and 8M.

## Centroids

- **Recipe:** e-means, 5 epochs, spherical, seed 20261112.
- **Positions:** each space's existing network (OpenAlex `UC_W2048_D3`, MiniLM F5).
- **Scoring:** exact references; d50 shown (exact is within 0.5 everywhere).
- **Reused:** MiniLM's 2M-row cells at 262K and 1M are F5's and Q5's fits.
- **Not fitted:** 2M centroids on OpenAlex's 6M rows. At 2^21 × 768 the e-means state alone is about 30 GB of the 32 GB GPU, and three attempts ran out of memory (in-GPU rows, then streamed 256K and 64K pieces). MiniLM's 2^21 cell fitted.

| Space | Centroids | Training rows | Train rows / centroid | Refs / centroid at 4M | Top 0.1% (4M / 8M) | B15 (4M / 8M) | B2000 (4M / 8M) | R1% (4M / 8M) | Topic retention (4M) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: |
| OpenAlex | 262K | 2M | 7.6 | 15 | 85.0 / 88.8 | 13.9 / 11.5 | 55.0 / 51.4 | 76.5 / 78.2 | 88.2 |
| | 262K | 6M | 22.9 | 15 | **87.0 / 92.0** | **17.2 / 14.3** | **56.5 / 53.3** | **77.2 / 79.0** | 86.0 |
| | 1M | 2M | 1.9 | 3.8 | 76.4 / 82.3 | 12.4 / 11.2 | 52.3 / 48.0 | 75.5 / 77.2 | 79.6 |
| | 1M | 6M | 5.7 | 3.8 | 73.8 / 84.0 | 14.8 / 15.0 | 55.7 / 51.5 | 77.2 / 78.9 | 80.7 |
| MiniLM | 262K | 2M | 7.6 | 15 | 77.7 / 82.5 | 10.1 / 8.2 | 44.3 / 39.7 | 70.9 / 72.3 | |
| | 262K | 6M | 22.9 | 15 | **81.0 / 86.4** | **12.5 / 10.3** | **45.0 / 41.2** | **71.5 / 73.0** | |
| | 1M | 2M | 1.9 | 3.8 | 68.5 / 75.3 | 9.3 / 8.1 | 42.3 / 37.5 | 69.8 / 71.1 | |
| | 1M | 6M | 5.7 | 3.8 | 65.5 / 77.0 | 10.6 / 10.2 | 42.6 / 37.7 | 70.6 / 72.2 | |
| | 2M | 6M | 2.9 | 1.9 | 64.4 / 74.3 | 10.1 / 10.0 | 42.0 / 37.5 | 70.0 / 71.6 | |

**Paired differences between neighboring cells** (d50; mean and 95% interval):

| Space | Comparison | References | Top 0.1% | B15 | R1% |
| --- | --- | ---: | --- | --- | --- |
| OpenAlex | 6M − 2M rows, 262K | 4M | +2.0 (1.3, 2.6) | +3.3 (2.9, 3.7) | +0.8 (0.2, 1.3) |
| | | 8M | +3.2 (2.6, 3.8) | +2.8 (2.4, 3.3) | +0.8 (0.2, 1.3) |
| | 6M − 2M rows, 1M | 4M | −2.6 (−3.6, −1.7) | +2.4 (1.9, 2.8) | +1.7 (1.1, 2.2) |
| | | 8M | +1.7 (0.9, 2.6) | +3.8 (3.4, 4.3) | +1.7 (1.1, 2.3) |
| | 1M − 262K, 2M rows | 4M / 8M | −8.6 / −6.5 | −1.5 / −0.3 | −1.0 / −1.0 |
| | 1M − 262K, 6M rows | 4M / 8M | −13.2 / −8.0 | −2.5 / +0.6 | −0.1 / 0.0 |
| MiniLM | 6M − 2M rows, 262K | 4M | +3.3 (2.5, 4.0) | +2.4 (2.1, 2.8) | +0.6 (−0.1, 1.2) |
| | | 8M | +4.0 (3.4, 4.6) | +2.1 (1.8, 2.5) | +0.7 (0.1, 1.3) |
| | 6M − 2M rows, 1M | 4M | −3.1 (−4.1, −2.1) | +1.3 (0.9, 1.6) | +0.8 (0.2, 1.4) |
| | | 8M | +1.7 (0.8, 2.7) | +2.1 (1.7, 2.5) | +1.1 (0.5, 1.8) |
| | 1M − 262K, 2M rows | 4M / 8M | −9.2 / −7.2 | −0.8 / 0.0 | −1.1 / −1.2 |
| | 1M − 262K, 6M rows | 4M / 8M | −15.5 / −9.4 | −2.0 / −0.1 | −0.9 / −0.8 |
| | 2M − 1M, 6M rows | 4M / 8M | −1.1 / −2.7 | −0.4 / −0.2 | −0.6 / −0.6 |

**Was the 1M-centroid loss in E1 and Q5 the training rows?** Partly, and less than the references per centroid.
- **More training rows help at a fixed count**, on both spaces, by 2 to 4 points of top 0.1%, 2 to 3.8 of B15 and 0.6 to 1.7 of R1% at 8M references.
- **They do not close the gap to 262K.**
  - At 6M rows, 1M centroids still trail 262K by 13 to 16 points of top 0.1% at 4M references and 8 to 9 at 8M.
  - On MiniLM, 2M centroids trail 1M by a further 1 to 3 points.
  - The gap shrinks as references grow: it is about 15 at 4M and 8 to 9 at 8M. The loss is set mainly by references per centroid (1.9 to 7.6 here), and T1 shows the order turning between 32M and 84.7M.
- **At 1M centroids, the extra rows cost top 0.1% while references per centroid are few.**
  - At 4M references, 6M-row 1M centroids trail 2M-row ones by about 3 points of top 0.1%, though B15 and R1% gain.
  - The same holds at 262K for 1M and 2M references: 66.1 against 62.8 on OpenAlex and 58.1 against 53.8 on MiniLM, at 1M references.
  - Better-fitted centroids are smaller and more specific, and need more references behind them to pay off.

## Networks

- **Fits:** `fit_seed`'s recipe through the F5 constructor, width 2048, 3D, seed 42, 650,874 updates.
  - N2 is 2M rows. MiniLM's N2 is F5's network; OpenAlex's N2 was fitted here (2.88 GPU-hours).
  - N6 is 6M rows, the same update count: MiniLM 2.76 GPU-hours, OpenAlex 3.01.
  - The graphs are exact 15-NN on the GPU (blocks of at most 4 GB, then UMAP 0.6 fuzzy edges): OpenAlex 6M in 38 minutes in all, MiniLM 6M in 22.
- **Layer under each network:** 262K centroids fitted on the same rows, at the network's positions, with exact references and d50 queries.
- **Scored** at 4M references. `model.pt` and the query, 8M-reference and training coordinates are saved for each.

| Space | Network | Training rows | Alone: top 0.1% | Alone: B2000 | Alone: R1% | + layer (d50): top 0.1% | + layer: B15 | + layer: B2000 | + layer: R1% | + layer: topic retention |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex | `UC_W2048_D3` (context) | 4M | 46.7 | 55.0 | 79.5 | | | | | |
| | N2 | 2M | 44.8 | 51.9 | 79.0 | 85.1 | 13.9 | 55.1 | 77.0 | 87.2 |
| | **N6** | 6M | **47.1** | **55.5** | **79.6** | **87.3** | **17.3** | **56.7** | **77.5** | 87.0 |
| MiniLM | N2 (= F5) | 2M | 35.7 | 41.7 | 74.1 | 77.7 | 10.1 | 44.3 | 70.9 | |
| | **N6** | 6M | **37.0** | **44.6** | **75.3** | **80.8** | **12.5** | **45.7** | **71.9** | |

**N6 − N2, paired** (mean and 95% interval):

| Space | Map | Top 0.1% | B15 | B2000 | R1% | Topic vote |
| --- | --- | --- | --- | --- | --- | --- |
| OpenAlex | network | +2.3 (1.6, 3.0) | +0.5 (0.3, 0.6) | +3.6 (3.1, 4.2) | +0.6 (0.2, 1.1) | +1.4 (0.2, 2.5) |
| | layer (d50) | +2.2 (1.5, 2.9) | +3.4 (3.0, 3.8) | +1.7 (1.0, 2.4) | +0.5 (−0.1, 1.1) | −0.1 (−1.3, 1.1) |
| MiniLM | network | +1.3 (0.6, 1.9) | +0.2 (0.0, 0.3) | +2.9 (2.3, 3.5) | +1.2 (0.7, 1.7) | |
| | layer (d50) | +3.1 (2.4, 3.8) | +2.4 (2.0, 2.7) | +1.5 (0.8, 2.2) | +1.0 (0.3, 1.6) | |

**The three answers.**
- **More rows make a better frame.**
  - On both spaces, N6 beats N2 on the network's own top 0.1% and R1%, and on the layer's B2000, all with intervals above zero.
  - The layer's R1% rises by 1.0 on MiniLM (above zero) and by 0.5 on OpenAlex (at the line).
  - The same update count over 3 times the rows is a better network. N6-long (twice the updates) was therefore not run: its condition was N6 failing to beat N2.
- **MiniLM's weak network is the space, not the rows.**
  - With one recipe at one size, OpenAlex's network reaches 44.8 top 0.1% at 2M rows and 47.1 at 6M. MiniLM's reaches 35.7 and 37.0.
  - Rows add 1 to 2 points to each; the 9- to 10-point gap stays.
  - MiniLM is harder to lay out in 3D. The layer recovers most of that: 80.8 against OpenAlex's 87.3.
- **Centroid count against training rows:** see the centroid section above. Rows help at a fixed count, but references per centroid set where a larger count starts to pay off.

**Second build of T1.** N6 beat N2 on MiniLM, so T1's 100M map was re-placed from its saved neighbor ids with N6 and rescored, as a second build (see T1's page).

**Cost.**
- **GPU: 11.4 GPU-stage hours.** That covers three fits (8.6), three graphs (1.0), nine e-means fits with their 8M searches (1.4), and four e-means runs that ran out of memory (0.4).
- **CPU: about 20 core-hours.** That covers data gathers, the fuzzy graphs, 22 cell placements and 60 scorings.
- **Storage: 38 GB.** That is training rows (18 GB), graphs (5 GB), searches and cells.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/t2/{openalex,minilm}/`:
  - `rows-6m.i64.npy`, `train6m.*.npy`, `data.json`;
  - `emeans-k*-n*/`, `search-k*-n*.json`;
  - `cells/`, `graph-n*/`, `fits/<fit>/{model-u650874.pt,fit.json,query.npy,reference.npy,train.npy}`;
  - `per-query/`.
- `gsv:.../g/t2/report.json`, `g/t2/n6long.json`.
- Code: `experiments/ruler_20261109/t2.py` and `t1_pop.py` (the MiniLM rows).
