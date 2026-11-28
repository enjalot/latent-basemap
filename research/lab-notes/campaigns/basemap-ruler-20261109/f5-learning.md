# F5: MiniLM on the ruler (instrument, network and layer)

**Question.** Every result so far is OpenAlex DenseOn or MONET DINO, both 768-d. The planned 100M build is MiniLM (all-MiniLM-L6-v2, 384-d). Does the network-plus-centroid design hold there, and with which lookup?

**Roles.** The October 19 benchmark's `minilm-mix` roles-v5, reused rather than redrawn:
- 4,096 `dev_queries`, `train_2m`, and the `proj_4m` prefix of `proj_8m` as references.
- These roles were allocated by seeded, component-disjoint ownership after removing the registered protected rows (478,825), the prior held-out registries of `minilm-base-2m` and `minilm-mixpilot-2m`, and the 239,080-row invalid-vector quarantine.
- Re-checked here on the row ids: zero protected, zero prior held-out and zero invalid rows in each role, and the roles pairwise disjoint.
- No dev query's identity component appears in training or references. `test_queries` was not opened.
- Manifest: `gsv:/data2/latent-basemap-research/ruler-20261109/f/f5/roles.json`.
- Vectors are read from the raw fineweb-edu, RedPajama-V2 and Pile shards in the benchmark's source order (405.5M rows) and unit-normalized, in 10 minutes.

**Instrument.** R1's neighbor measures from `basemap.ruler.score` on exact float32 truth at 1M, 2M and 4M references (`build_context`, CPU). MiniLM has no labels.

**Network.** `UC_W2048_D3`-type: the R3 2M recipe (`fit_seed.py`) at width 2048, 3D, seed 42, 650,874 updates.
- Graph: exact cosine 15-NN among the 2M training rows on the GPU (128 s), then UMAP 0.6 fuzzy edges (48.4M).
- Against R3's OpenAlex 3D control, the constructor differs only in width, the graph, and 23 against 22 epochs (set by the edge count).
- The fit took 10,010 s (2.8 GPU-hours) at 9.0 GB peak. `model.pt` and query, reference and training coordinates are saved.
- This is not the universality campaign's 4M-row `UC_W2048_D3` recipe; the plan asked for the 2M training rows.

**Layer.**
- e-means, spherical, 5 epochs, 262,144 centroids on the 2M training rows (13 s, Triton). All centroids are live.
- Positions come from projecting the centroids through the network. 15 nearest centroids, `micro_source10`.
- pq32 (32 sub-vectors of 12 dimensions) is fitted on the first 500K training rows.

**Result at 4M references.** Paired differences against the network alone, with 95% intervals over queries:

| Map | Top 0.1% | Top 1% | B15 | B2000 | R0.1% | R1% | Similarity retention |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| Network | 35.7 | 66.1 | 1.4 | 41.7 | 51.0 | 74.1 | 50.4 |
| Layer, exact / exact | **77.7 (+42.1 [+41.2, +43.0])** | 93.2 | 10.2 | 44.4 (+2.7) | 51.3 (+0.3) | 70.8 (−3.3) | 74.0 |
| Layer, pq32 / pq32 | 69.3 (+33.7 [+32.7, +34.5]) | 91.1 | 7.9 | 38.3 (−3.4) | 45.4 (−5.6) | 67.6 (−6.5) | 70.3 |
| **Layer, exact / d50** | **77.7 (+42.0 [+41.2, +43.0])** | 93.2 | 10.1 | 44.3 (+2.6) | 51.2 (+0.2) | 70.9 (−3.2) | 74.0 |

**By reference count** (top 0.1% / B15 / R1%):

| Map | 1M | 2M | 4M |
| --- | --- | --- | --- |
| Network | 35.2 / 3.7 / 71.4 | 35.5 / 2.4 / 73.0 | 35.7 / 1.4 / 74.1 |
| Layer, exact | 58.1 / 12.0 / 66.8 | 70.0 / 11.6 / 69.0 | 77.7 / 10.2 / 70.8 |
| Layer, pq32 | 52.7 / 9.2 / 64.4 | 62.3 / 8.8 / 66.3 | 69.3 / 7.9 / 67.6 |
| Layer, d50 | 58.1 / 11.9 / 67.0 | 70.0 / 11.5 / 69.1 | 77.7 / 10.1 / 70.9 |

**Verdict: pass.**
- With exact lookup, the layer beats the network on top 0.1% by 42.1 points, with a paired interval well above zero.
- d50 keeps 100% of that gain (42.0 of 42.1), against a bar of two thirds. Its reranked 15 overlap the exact 15 in 85% of slots.

**pq32 costs less on 384-d MiniLM than on the 768-d spaces.** On both sides it keeps 80% of the exact gain on top 0.1%, against 68% on MONET (E3). On OpenAlex the code cost 10 points of topic retention (E2). The code still costs mid-range structure: R0.1% −5.6 and B2000 −3.4 against the network, where the exact layer holds both. With d50, a client does not need to accept that loss.

**What is different about MiniLM.**
- **The network alone is weak here.** Only 36% of its 15 nearest fall in the true top 0.1%, against 77% on MONET, and B15 is 1.4. MiniLM's 384-d space is harder to lay out in 3D at this width and these 2M rows.
- **The layer gains far more,** +42 points on top 0.1% against +17 on MONET.
- **The layer holds mid-range structure here.** B2000 rises by 2.7 and R0.1% is unchanged, while on OpenAlex and MONET the layer cost 5 to 14 points of B2000. Only R1% falls, by 3.3, as on the other spaces.
- **The layer's gain grows with references.** Its top-0.1% share climbs from 58 at 1M to 78 at 4M while the network stays flat, because more references per centroid means the 15 nearest centroids carry more of a query's neighborhood. Q5 extends this to 8M.

**Cost.**
- GPU, about 2.9 GPU-stage hours:
  - the fit, 2.8 hours;
  - the graph, 128 s;
  - e-means, 13 s;
  - searches, about 2 minutes, including a first graph attempt that ran out of memory on a 16 GB score block.
- CPU: about 4 core-hours for the gather, context, fuzzy graph, placements and scores.
- Storage: 17 GB, including 6.1 GB of reference vectors and 3 GB of training vectors.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/f5/`:
  - `roles.json`;
  - vectors (`queries.f32.npy`, `train2m.f32.npy`, `ref4m.f32.npy`);
  - `context/`;
  - `graph/`;
  - `fit-minilm-A2000000-w2048-d3-s42/` (`model-u650874.pt`, `query.npy`, `reference.npy`, `train.npy`, `fit.json`);
  - `emeans-k262144/`;
  - `cell-{exact,pq32,d50}/`;
  - `per-query/`.
- Code: `experiments/ruler_20261109/f5.py`, `f5_chain.sh`.
