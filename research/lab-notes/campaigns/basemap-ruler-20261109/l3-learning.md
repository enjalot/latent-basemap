# L3: is a layout's fine structure a function of the neighbors?

**Question.** Three seeded window layouts of the 255K OpenAlex panel agree on some neighbor relations and disagree on others. Can a held-out point be put back from its embedding neighbors, and can a network learn the layout well enough to do the same? Are the relations every layout shares easier to recover than each layout's own?

**Setup.** Store rows 0 to 249,999 are references and rows 250,000 to 254,999 the 5,000 queries. No row at or above 255,000 is read. The layouts are the three `potts2-s{42,43,44}` windows fits (`oa-2000000-N2-common-v3-...-trustfermi_tau0.1-r1-u8192`), which placed references and queries jointly. A relation is a true top-15 neighbor (validation source truth) that the layout puts among the query's 15 nearest map references. A relation is **shared** when all three layouts keep it and **own** when only one does. Each query has 3.50 shared relations and 0.69 to 0.73 own relations per seed. The fitted B15 is 36.0 to 36.3%.

| Placement of held-out queries (references fixed) | B15 | Shared relations recovered | Own relations recovered |
| --- | ---: | ---: | ---: |
| Fitted (joint layout, the reference) | 36.0–36.3 | 100 | 100 |
| Nearest source: the position of the query's nearest reference in the embedding | 28.3–28.5 | 69.3–69.7 | 38.7–41.5 |
| Mean of the 15 nearest references' positions | 4.8–5.2 | 13.2–14.6 | 4.7–5.6 |
| Student, 1024×4, 60 epochs (6 s) | 0.12–0.18 | 0.19–0.28 | 0.06–0.15 |
| Student, 2048×4, 1,500 epochs (410 s) | 0.39–0.42 | 0.77–0.85 | 0.30–0.38 |

Ranges are over the three seeds.

**The split.** The neighbors carry the shared structure and only about 40% of each layout's own structure. Copying the nearest reference's position recovers 70% of shared relations but only 40% of own relations, in every seed. What one seed does that the others don't comes from the joint optimization, not from the embedding neighborhood.

**Students fail at both.** The long students fit the 250K references almost exactly (training RMSE about 1e-6 standard deviations). Held-out queries still land a median of 25 times the 15-neighbor radius away from their fitted positions. They recover under 1% of either kind of relation. The short students were underfit (RMSE 0.21 standard deviations) and did no better. In this panel the map coordinates are not a smooth function of the embedding that an MLP of this size learns from 250K points. Nearest-source lookup beats it by about 70 times on B15.

**What changed our understanding.**
- A layout seed's fine structure is mostly shared. 3.5 of the roughly 5.4 relations a layout keeps per query are kept by all three seeds.
- The shared part can be put back from neighbors alone, which supports a reference layer over a learned global function.
- The per-seed remainder is partly lost under any query-style placement. Expect about 30% of a fitted map's B15 to disappear when points are placed rather than fitted, as in L2.

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/l3/` holds `placement.json`, `students.json`, `students-long.json`, and `student{,-long}-s{42,43,44}/{model.pt,query.npy,reference-fit.npy,train.json}`. Code: `experiments/ruler_20261109/l3.py`. GPU use was about 21 minutes across six students, each under the GPU lease.
