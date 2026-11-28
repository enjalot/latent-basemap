# P1: a map from the index alone

**Why.** The cheapest map a Lance user could have is one made from the index they already built: its partition centroids get positions, and each row sits at or around its partition. P1 measures how good that is, on the default index and on a 32,768-partition index.

**Run.** 2026-11-19 10:57 PM to 2026-11-20 10:10 AM Eastern, in pieces between other lanes. Code: `gsv:~/code/latent-basemap/experiments/lance_maps_20261119/maps.py` (tops, placements), `lmg.py` (15 nearest partitions per row, scores). Outputs: `gsv:/data2/latent-basemap-research/lance-maps-20261119/idx/<space>/<index>/top-*.npy`, `maps/<space>/<index>.<top>.<arm>/` (each with `score.json` and per-query `score.npz`).

## Arms

- **Tops** (positions of the partition centroids): cuML UMAP 3D of the unit centroids (15 neighbors, min_dist 0.1, cosine; seconds), and L1's `net-c100` network trained on the centroids (100,000 updates; 27 to 33 GPU-minutes each).
- **I0**: each row at its partition's position (Lance's own assignment). Queries (Wikipedia, outside the table) at their nearest partition.
- **I1**: each row placed by micro_source10 (radius 0.45) among its 15 nearest partition centroids, from its stored vector (one GPU pass for the 15 nearest, one CPU placement pass).
- **I1c**: the same from the row's PQ decode (partition centroid plus codebook), so no vector is read; the 15 nearest are those of the decoded vector.
- **Ref**: L2's recipe on Wikipedia (e-means 2^15 / 2^18 / 2^20, UMAP top, chain, exact 15 at 2^20) and M1's chain on MONET, read in place and rescored by the same scorer (which reproduces their records exactly).
- **Indexes**: default s1 (LanceDB defaults), the default with exact row assignment (`dfx`, P0), and 32,768 partitions trained by Lance (`p32k`) or given our e-means 2^15 (`e32k`).

Scores: wider score at 15 / 100 / 400 / 2,000 / 10,000 neighbors (share of a query's k nearest map rows in its true top 0.1%), the shares at 0.1% and 1%, B15; 4,096 development queries; paired 95% intervals in `gsv:/data2/latent-basemap-research/lance-maps-20261119/p1-table-<space>.md`.

## Wikipedia (41,963,755 rows)

| Index | Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| | **Ref** (L2 recipe) | 95.9 | 85.6 | 66.6 | 43.4 | 22.7 | 13.3 | 18.9 | 13.4 |
| default (4,096) | I0, UMAP | 34.4 | 36.5 | 36.7 | 37.5 | 36.4 | 17.6 | 26.3 | 0.0 |
| | I1, UMAP | 51.1 | 49.9 | 48.0 | 44.2 | 37.1 | 17.9 | 26.4 | 0.6 |
| | I1c, UMAP | 46.3 | 44.9 | 43.5 | 41.1 | 36.6 | 17.7 | 26.2 | 0.3 |
| | I0, net | 34.4 | 36.5 | 36.7 | 37.5 | 36.3 | 17.3 | 25.7 | 0.0 |
| | I1, net | 51.5 | 49.9 | 47.9 | 44.1 | 37.0 | 17.7 | 25.8 | 0.6 |
| default, exact assignment | I0, UMAP | 34.9 | 36.9 | 37.3 | 37.9 | 36.9 | 17.9 | 25.9 | 0.1 |
| | I1, UMAP | 51.8 | 50.4 | 48.5 | 44.6 | 37.3 | 18.0 | 25.8 | 0.6 |
| 32,768, Lance's k-means | I0, UMAP | 61.6 | 62.3 | 62.9 | 52.1 | 30.4 | 17.6 | 22.8 | 0.3 |
| | I1, UMAP | 71.9 | 70.4 | 67.9 | 54.1 | 31.3 | 18.1 | 23.1 | 1.7 |
| | I1c, UMAP | 67.0 | 66.1 | 64.7 | 52.4 | 30.6 | 17.7 | 22.8 | 1.0 |
| | I1, net | 71.8 | 70.1 | 67.5 | 54.6 | 32.5 | 19.8 | 24.3 | 1.6 |
| 32,768, our e-means | I0, UMAP | 64.8 | 66.5 | 67.0 | 53.0 | 26.8 | 15.4 | 21.1 | 0.4 |
| | **I1, UMAP** | 79.1 | 77.9 | 75.6 | 56.6 | 28.2 | 16.1 | 21.4 | 2.7 |
| | I1c, UMAP | 72.6 | 71.3 | 69.1 | 53.2 | 27.0 | 15.5 | 21.2 | 1.3 |
| | **I1, net** | 79.0 | 77.6 | 75.3 | 57.2 | 30.7 | 18.6 | 23.1 | 2.6 |

Seeds (three default builds, each with its own UMAP seed, I0): 34.4 / 36.4 / 36.9 / 37.6 / 36.4 mean, spread at most 0.3.

## MONET (19,334,153 rows)

| Index | Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| | **Ref** (M1 chain) | 98.7 | 94.8 | 88.1 | 68.8 | 50.5 | 39.7 | 36.7 | 13.1 |
| default (2,360) | I0, UMAP | 45.7 | 46.8 | 46.9 | 46.6 | 41.2 | 30.3 | 34.4 | 0.1 |
| | I1, UMAP | 74.8 | 73.6 | 71.8 | 68.0 | 54.2 | 38.2 | 38.2 | 2.3 |
| | I1c, UMAP | 63.4 | 62.1 | 60.0 | 55.8 | 43.7 | 31.3 | 34.1 | 1.3 |
| | I0, net | 45.7 | 46.8 | 46.9 | 46.5 | 40.9 | 29.6 | 33.9 | 0.1 |
| | I1, net | 74.8 | 73.9 | 72.1 | 68.3 | 53.9 | 37.3 | 38.1 | 2.6 |
| default, exact assignment | I0, UMAP | 59.7 | 60.8 | 60.8 | 60.7 | 53.9 | 38.0 | 38.8 | 0.1 |
| | I1, UMAP | 75.5 | 74.4 | 72.9 | 69.1 | 54.9 | 38.3 | 38.7 | 2.4 |
| 32,768, Lance's k-means | I0, UMAP | 81.5 | 81.5 | 81.1 | 64.4 | 45.8 | 34.8 | 32.7 | 1.0 |
| | I1, UMAP | 93.4 | 92.7 | 90.8 | 72.0 | 52.9 | 40.7 | 34.9 | 6.0 |
| | I1c, UMAP | 87.1 | 85.8 | 83.7 | 65.8 | 46.6 | 35.4 | 32.6 | 4.2 |
| | I1, net | 93.4 | 92.5 | 90.7 | 73.4 | 57.3 | 44.8 | 36.7 | 5.7 |
| 32,768, our e-means | I0, UMAP | 81.0 | 80.9 | 79.6 | 59.2 | 41.4 | 32.2 | 31.8 | 1.1 |
| | **I1, UMAP** | 96.2 | 95.5 | 92.6 | 69.5 | 49.8 | 38.9 | 35.1 | 7.2 |
| | I1c, UMAP | 87.3 | 85.2 | 81.6 | 59.8 | 41.7 | 32.3 | 31.9 | 4.8 |
| | **I1, net** | 96.1 | 95.5 | 92.8 | 73.0 | 56.4 | 44.5 | 37.6 | 6.9 |

Seeds (I0): mean 46.4 / 47.5 / 47.6 / 47.3 / 41.8, spread up to 1.6 (the giant partitions differ from build to build).

Paired against Ref (95% interval), the best index-only maps:

| Space | Map | 15 | 100 | 400 | 2,000 | 10,000 | share 1% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wikipedia | default, I1, UMAP | −44.8 ± 0.8 | −35.7 ± 0.8 | −18.6 ± 0.7 | +0.8 ± 0.7 | +14.4 ± 0.5 | +7.6 ± 0.3 |
| | e-means 32,768, I1, net | −16.9 ± 0.6 | −8.0 ± 0.5 | +8.7 ± 0.5 | +13.8 ± 0.6 | +8.0 ± 0.4 | +4.3 ± 0.2 |
| MONET | default, I1, UMAP | −24.0 ± 0.9 | −21.2 ± 0.8 | −16.3 ± 0.8 | −0.8 ± 0.8 | +3.7 ± 0.6 | +1.5 ± 0.4 |
| | e-means 32,768, I1, net | −2.7 ± 0.3 | +0.6 ± 0.3 | +4.7 ± 0.4 | +4.2 ± 0.6 | +5.9 ± 0.5 | +0.9 ± 0.3 |

## What it shows

- **The default index alone gives a far-range map and nothing near.** At 2,000 neighbors and beyond, a row placed among its 15 nearest partitions matches or beats the reference on both spaces (Wikipedia +14.4 at 10,000 and +7.6 in the share at 1%). Below the partition size (10,000 rows on Wikipedia, 8,000 on MONET) it has no resolution: 51 and 75 at 15.
- **The 32,768-partition index is most of the way.** With one centroid per 1,280 (Wikipedia) or 590 (MONET) rows, I1 reaches 79 and 96 at 15 and beats the reference at 400 to 10,000. On MONET it is within 3 points of the reference at 15 and ahead from 100 on. **Our e-means centroids beat Lance's own** at the same count by 7 points (Wikipedia) and 3 points (MONET) at 15 to 400.
- **The top matters little up close and some far out.** Network and UMAP tops agree within 0.5 to 2,000 neighbors; the network adds 2 to 7 points at 10,000 and in the share at 0.1% (L1's finding again).
- **Exact row assignment matters for I0 only.** MONET I0 goes from 45.7 to 59.7 with exact assignment (the giant partitions put unrelated rows at one position), but I1 changes by less than 1 point, because I1 uses each row's own nearest centroids, not Lance's partition.
- **Placement from PQ codes alone (I1c) costs 4 to 12 points at 15 to 400** against the stored vector (Wikipedia default −4.8 at 15; MONET e-means 32,768 −8.9). A map built from the index files without reading the vectors is possible but visibly worse; reading the vectors once is the better trade.

## Cost

| Step | Wikipedia | MONET |
| --- | --- | --- |
| UMAP top | under 5 s GPU (4,096 or 32,768 points) | same |
| Network top | 27 to 33 GPU-min (0.45 to 0.55 GPU-h) | 29 to 33 GPU-min |
| 15 nearest partitions per row | 1 GPU pass, 1.5 to 3 min (vectors) or 15 to 50 s (PQ codes) | 1 GPU pass, 1 to 2 min |
| I0 | nothing (positions = top[assignment]) | |
| I1 / I1c placement | 1 CPU pass: 530 s at 12 processes (1.75 core-h) for 4,096; 820 to 1,410 s at 6 processes (1.3 to 2.3 core-h) for 32,768 | 500 s at 12 (1.6 core-h); 720 to 890 s at 6 (1.2 to 1.5 core-h) |
| Bytes written | 0.5 GB per layer (I0: none) | 0.23 GB per layer |
| Passes over the vectors | I0: 0; I1: 2 (search, placement); I1c: 0 | same |
