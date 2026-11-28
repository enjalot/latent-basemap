# L1: compressed codes for the neighbor lookup

**Question.** Does placement keep its label gain when the query's in-tile source neighbors come from compressed reference codes?

**Arms.** Only the lookup changes: the query's 15 nearest references in its tile, and the reference vectors used for the source Gram. Queries stay exact. Tile routing, starts and updates are unchanged; the whole October chain is rerun per arm, including the GPU fermi stage. PCA and PQ are fitted on 500K benchmark `train_4m` rows only. PCA to 96 numbers explains 46.7% of variance.

| Arm (4M refs) | Anchor overlap with exact | B15 | Topic kept | Topic gain vs UC | Share of exact gain | In true top 0.1% | In true top 1% | Top-1% gain vs UC | Reference bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exact | 100% | 32.24 | 90.6 | +28.1 | 100% | 93.8 | 99.0 | +23.8 | 6.14 GB (float16) |
| pca96-f32 | 47.7% | 22.65 | 84.7 | +22.1 | 79% | 91.0 | 98.5 | +23.3 | 1.54 GB + 0.3 MB basis |
| pca96-int8 | 47.7% | 22.65 | 85.0 | +22.4 | 80% | 91.0 | 98.5 | +23.3 | 384 MB + 0.3 MB |
| pq32 | 42.7% | 23.36 | 85.9 | +23.3 | 83% | 90.9 | 98.5 | +23.4 | 128 MB + 0.8 MB codebook |

**No-layout baselines** (each lookup's 15 nearest of all 4M references, no map):

| Lookup | Topic kept | In true top 0.1% | In true top 1% | Sim. retention | Overlap with true 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| exact | 100.9 | 100 | 100 | 100 | 100 |
| pca96-f32 | 88.0 | 99.8 | 100 | 91.5 | 39.1 |
| pca96-int8 | 88.2 | 99.8 | 100 | 91.5 | 39.0 |
| pq32 | 88.1 | 98.3 | 99.96 | 89.2 | 34.8 |

**Pass.** Every arm keeps more than two thirds of the exact arm's gain on topic retention (79 to 83%) and on top-1% share (98%). The MONET conditions could not be evaluated (no MONET tile system). **pq32 is the best passing arm** and goes to L2.

**What changed our understanding.** Compression costs about 13 points of topic retention in a plain neighbor list (101 to 88) but only 5 points once placed on the map (91 to 86), because the map already loses most of what compression removes. Placing a point on the map costs 10 points with exact vectors and 2 with PQ codes. A plain PQ neighbor list keeps more topic accuracy (88.1) than any map; the map's job is navigation, not label lookup.

**Cost per request.** The race stage takes 0.085 to 0.09 CPU seconds per query single-threaded in every arm (the lookup is a dot product over one tile, about 8K references). A request needs the codes, the 4M fitted coordinates (64 MB as float64), the tile owners and bounds, and the codebook: about 200 MB for pq32 against 50 MB for the `UC_W2048_D3` network.

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/l1/` (codes, PCA, PQ), chain outputs in `l0/chain/<arm>/`, scores in `l0/l0-scores.csv` and `l0/per-query/`. Code: `l1_lookup.py`, `l1_baseline.py`, `l0_chain.py`.
