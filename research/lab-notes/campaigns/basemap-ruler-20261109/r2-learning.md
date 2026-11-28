# R2: one MiniLM panel across eras

**Question.** Is the later recipe better than the July and August ones on the same instrument?

**Instrument.** 4,096 development queries of the benchmark's MiniLM web mix, against 1M held-out references (`ref_heldout`) and 4M projection references (`proj_4m`). Queries and references are the same for every map. No topic labels exist for this panel, so scores are recall and similarity tolerance.

| Map (proj_4m, 4M references) | B15 | B2000 | R0.1% | R1% | Far tail | In true top 1% | Similarity retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| July 150M (R0101), fitted on part of the panel | 0.45% | 28.3% | 39.8% | 68.3% | 15.2% | 52.9% | 43.1% |
| August champion, 2M rows | 0.57% | 34.0% | 45.1% | 72.9% | 12.5% | 54.9% | 43.8% |
| October benchmark N2, 2M rows | 0.55% | 33.4% | 44.9% | 73.3% | 13.2% | 54.3% | 43.5% |

**What changed our understanding.** The August and October maps are about tied, and both beat the July 150M map by about 5 points of R0.1% and 4.5 to 5 points of R1%, even though the July map saw about 45% of this panel in training and had 75 times the rows. The July gap is about training recipe, not data volume. Results at 1M held-out references show the same order.

**Training exposure, per row.**

| Map | Panel rows in its training set |
| --- | --- |
| July 150M | Fitted, not unseen. About 44.5% of the queries and references fall in the first 50M rows of their corpus, which is the balanced 150M set. This is range-based and ignores the 1.9% of rows the set excluded. |
| August champion | 0.56 to 0.58% of panel rows match a substrate row by rounded-vector hash (23 of 4,096 queries; 5,755 of 1M; 23,284 of 4M). |
| October N2 | Zero, by stable id, for all three roles. |

**Caveats.**
- No November recipe exists on MiniLM, and no October 4M MiniLM neural map was ever fitted, so that row is missing. The plan asked for both; this table cannot say how November compares.
- The July map trained on int8-dequantized vectors and is projected here from float32 originals.
- Each row is one fit. R3's seed spread on OpenAlex and MONET is the nearest guide to how much these gaps could move by chance.

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/r2/` (`context/`, `coords/`, `per-query/`). Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/r2.py`.
