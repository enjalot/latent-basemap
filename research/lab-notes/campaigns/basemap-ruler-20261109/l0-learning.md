# L0: the exact-lookup tile baseline, reproduced and scored on labels

**Question.** Does the October tile system with fitted references keep label structure that the global network loses, at 4M references?

**Cells.** Both on the October 19 benchmark's OpenAlex roles: 4,096 `dev_queries` and the `proj_8m` references (not R1's universality roles; no benchmark row is in the protected-row registry, `test_queries` never opened).
- Fitted references: `support4m-reference4m-direct512-cold1000-s42`, 512 tiles under the 4M-row parent, 4M fitted references, query placement `queryrace_halving8to4` (eight starts, best four kept).
- Frozen support: `scale2m-N2-metis256-s42-tsne15_heavy-s42`, tiles fitted on 2M training rows, 8M references and the queries inserted by `micro_source10`.

**Reproduction.** In the pinned environment, my runner drives the saved October core functions stage by stage (`experiments/ruler_20261109/l0_chain.py`). With October's anchors, preparation, `micro_source10`, `querygeometry_source15_r1`, `querylines8_s2` and the race are bitwise identical to the saved arrays. Recomputing the anchors on CPU (float32, stable ties) matches 4,093 of 4,096 rows (one anchor differs in total, a GPU/CPU near-tie); with the GPU fermi stage replayed, the final race output is still bitwise identical to October's. B15 32.2445% (target 32.2445%). The frozen-support cell rescored from saved coordinates gives 12.127% at 8M (target 12.127%). The map layouts were not refitted; their saved coordinates are hash-bound.

**Scores** (4,096 queries; retention = map / embedding with paired family-free query bootstrap; gain = paired difference against `UC_W2048_D3` projected onto the same queries and references):

| Map | Refs | B15 | Field kept | Subfield kept | Topic kept | Topic gain vs UC | In true top 0.1% | In true top 1% | Sim. retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiles, fitted refs | 4M | 32.24 | 96.5 | 94.6 | 90.6 | +28.1 [25.2, 30.8] | 93.8 | 99.0 | 85.4 |
| Tiles, frozen 2M support | 4M | 13.25 | 92.1 | 87.1 | 83.6 | +21.0 [18.0, 24.0] | 80.3 | 95.4 | 73.5 |
| Tiles, frozen 2M support | 8M | 12.13 | 93.6 | 88.8 | 84.1 | +23.7 [20.7, 26.4] | 84.4 | 96.5 | 73.9 |
| `UC_W2048_D3` | 4M | 2.83 | 88.8 | 76.0 | 62.6 | | 46.7 | 75.2 | 53.6 |
| `UC_W2048_D3` | 8M | 1.78 | 88.7 | 74.9 | 60.4 | | 47.0 | 75.0 | 51.6 |

The tiles lose broad recall: R1% 72.8 against 79.5 for the network at 4M.

**Stop rule.** OpenAlex, 4M references: topic retention 90.6% against the 70% line, gain interval above zero. **Passes; L1 and L2 run.** The MONET half of the rule could not be evaluated: no MONET tile system with fitted references exists in the saved records, and L0 is defined as reproducing saved artifacts. Exposure: `UC_W2048_D3`'s training rows include 872,937 of the first 4M `proj_8m` references (21.8%); the benchmark dev queries are unseen by it. That favors the network.

**What changed our understanding.** The 255K panel's label result holds at 4M references: fitted-reference tiles keep 91% of topic accuracy against 63% for the best global network, about 30 seed standard deviations. Most of it survives without fitting the references (frozen 2M support keeps 84%), so the gain does not need the references to be fitted.

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/l0/` (`chain/`, `per-query/`, `context/`, `coords/UC_W2048_D3/`, `l0-scores.csv`, `labels.npz`). Code: `experiments/ruler_20261109/l0_data.py`, `l0_chain.py`, `l0_score.py`, `l1_lookup.py`. The rank scorer gained an opt-in float64 path (`basemap/coarse/rank.py`, `allow_float64`), default unchanged, because the tile maps are float64.
