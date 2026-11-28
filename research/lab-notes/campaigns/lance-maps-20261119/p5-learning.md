# P5: lookup as search

**Why.** If a map's centroids are to become the index's partitions, search must not suffer; and if the map's own centroid table can answer nearest-neighbor queries, a product needs one structure, not two.

**Run.** 2026-11-20 7:28 AM to 3:14 PM Eastern. The IVF_PQ sweeps were repeated at the end on a quiet machine (load 2 to 4, nothing else of this run active, 12 Lance threads), and those are the numbers below; the other rows were measured beside other jobs and their latencies are marked. Code: `search.py` (`lance` sweeps, `cent` centroid lookups). Outputs: `gsv:/data2/latent-basemap-research/lance-maps-20261119/p5/<space>/*.json` (`*-quiet.json` for the repeats).

**Setup.** 500 development queries, one at a time; k = 100. Truth: our exact top 100 on Wikipedia and MONET (MONET drops the query's own row); the SISAP public gold standard on LAION (our own exact pass agrees with it on 99.97% of the top 100). Bytes read are Lance's scan statistics; "reranked" is k x refine_factor.

## IVF_PQ on Wikipedia (42.0M x 384, PQ 24 bytes), quiet

| Index | Partitions | nprobes 16, refine 20: R@10 / R@100 / ms | nprobes 64, refine 20 | nprobes 256, refine 20 | MB read |
| --- | ---: | --- | --- | --- | ---: |
| Default (LanceDB) | 4,096 | 0.847 / 0.766 / 11.8 | 0.941 / 0.841 / 14.5 | 0.971 / 0.859 / 26.3 | 2.0 |
| Default, exact assignment | 4,096 | 0.851 / 0.773 / 11.0 | 0.944 / 0.846 / 14.1 | 0.970 / 0.863 / 25.7 | 2.0 |
| Lance k-means, 32,768 | 32,768 | 0.706 / 0.636 / 14.0 | 0.851 / 0.766 / 14.5 | 0.935 / 0.832 / 19.1 | 2.1 to 2.5 |
| **Our e-means 2^15 as partitions**, unit centroids | 32,768 | 0.770 / 0.667 / 13.3 | 0.853 / 0.721 / 14.5 | 0.887 / 0.733 / 19.6 | 2.1 to 2.9 |
| **Our e-means 2^15, rescaled to their members' mean** | 32,768 | 0.787 / 0.706 / 13.5 | 0.891 / 0.799 / 14.5 | 0.945 / 0.839 / 19.6 | 2.1 to 2.8 |
| IVF_RQ default (8 bits per dimension, 16 GB), no refine (loaded machine) | 4,096 | 0.852 / 0.818 / 38 | 0.950 / 0.935 / 88 | 0.980 / 0.978 / 292 | 33 / 138 / 530 |

## IVF_PQ on MONET (19.3M x 768, PQ 48 bytes), quiet

| Index | Partitions | nprobes 16, refine 20 | nprobes 64, refine 20 | nprobes 256, refine 20 | MB read |
| --- | ---: | --- | --- | --- | ---: |
| Default (LanceDB) | 2,360 | 0.921 / 0.896 / 17.1 | 0.939 / 0.913 / 29.0 | 0.945 / 0.916 / 56.3 | 3.4 |
| **Default, exact assignment** | 2,360 | 0.974 / 0.953 / 13.4 | 0.989 / 0.969 / 17.9 | 0.994 / 0.973 / 36.0 | 3.4 |
| Lance k-means, 32,768 | 32,768 | 0.873 / 0.849 / 18.3 | 0.935 / 0.919 / 21.8 | 0.957 / 0.936 / 32.7 | 3.3 to 5.2 |
| Our e-means 2^15, unit | 32,768 | 0.875 / 0.862 / 18.2 | 0.900 / 0.880 / 20.9 | 0.907 / 0.886 / 30.2 | 3.4 to 8.5 |
| Our e-means 2^15, rescaled | 32,768 | 0.836 / 0.815 / 18.5 | 0.894 / 0.871 / 22.1 | 0.916 / 0.890 / 36.3 | 3.4 to 5.7 |
| IVF_RQ default (15.3 GB), no refine (loaded) | 4,096 | 0.936 / 0.933 / 22 | 0.971 / 0.973 / 36 | 0.978 / 0.984 / 36 | 24 / 49 / 89 |
| IVF_HNSW_SQ default (19.2 GB, 18 partitions), 100 queries (loaded) | 18 | nprobes 1, ef 128: 0.857 / 0.835 / 1,871 | nprobes 2, ef 128: 0.939 / 0.934 / 3,025 | nprobes 4, ef 300: 0.958 / 0.959 / 2,706 | 740 / 2,664 / 4,498 |

## IVF_PQ on LAION (30.4M x 768, PQ 48 bytes, SISAP gold standard), load 3 to 5

| Index | Partitions | nprobes 16, refine 20 | nprobes 64, refine 20 | nprobes 256, refine 20 |
| --- | ---: | --- | --- | --- |
| Default (LanceDB; 97.5% of rows in their nearest partition) | 3,707 | 0.932 / 0.888 / 15.2 | 0.971 / 0.933 / 20.0 | 0.979 / 0.941 / 38.3 |
| Lance k-means, 32,768 | 32,768 | 0.861 / 0.805 / 18.6 | 0.938 / 0.900 / 21.0 | 0.968 / 0.930 / 30.3 |
| Our e-means 2^15, unit | 32,768 | 0.913 / 0.877 / 20.7 | 0.956 / 0.922 / 24.0 | 0.967 / 0.932 / 35.1 |
| Our e-means 2^15, rescaled | 32,768 | 0.911 / 0.869 / 20.4 | 0.963 / 0.926 / 23.8 | 0.977 / 0.941 / 34.4 |

## Training at 32,768 partitions (quiet repeats, 12 threads)

| | Wikipedia | MONET | LAION (loaded) |
| --- | ---: | ---: | ---: |
| Lance's k-means (CPU, 8.4M-row sample, hierarchical) | 69 s (IVF training), 272 s whole build | 152 s, 375 s | build 1,987 s |
| Our e-means 2^15 (GPU, every row, 3 epochs) | 173 s (record: 509 s, feeder-bound) | 128 s (record: 75 s) | 1,444 s (feeder-bound under load) |
| Lance build given our centroids (PQ training + assignment) | 274 s | 197 s | 1,053 s |

## Our centroid lookup returning rows

Query to the nearest fine centroids (exact float32 in numpy), their member rows read with Lance `take`, reranked by their stored vectors. Measured beside other jobs, so latency is an upper bound.

| Space | Lookup | Centroids opened | R@10 / R@100 | ms | Rows reranked | Vector MB |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Wikipedia | global 2^20 (L2) | 64 | 0.852 / 0.741 | 200 | 3,174 | 2.4 |
| | | 1,024 | 0.972 / 0.948 | 868 | 47,128 | 36 |
| | P2's fine level (16 partitions probed) | 256 | 0.830 / 0.776 | 290 | 17,998 | 14 |
| MONET | global 2^18 (M1) | 16 | 0.947 / 0.890 | 39 | 1,555 | 2.4 |
| | | 64 | **0.990 / 0.977** | 81 | 5,721 | 8.8 |
| | P2's fine level (16 probed) | 64 | 0.958 / 0.944 | 192 | 4,822 | 7.4 |

## What it shows

- **Our centroids as partitions do not hurt search when rescaled, and help at low probe counts on two of three spaces.** At 32,768 partitions, e-means centroids rescaled to their members' mean beat Lance's own k-means at nprobes 16 and 64 on Wikipedia (+8 and +4 points of R@10) and LAION (+5, +2.5), and match it at 256. On MONET they trail by 4 points at 64 and 256. Passed in as unit vectors (as e-means returns them), they lose up to 5 points at high probe counts on Wikipedia: PQ residuals then carry the radial offset between the unit centroid and the members, which costs code accuracy. **On Wikipedia, rescaling (one pass, 181 s) removes the loss; on MONET it does not** (unit 0.875 against rescaled 0.836 at nprobes 16), so MONET's gap to Lance's centroids has another cause, not found here.
- **On these spaces the default 4,096-capped index is the better search index anyway**: at the same latency it is equal or better than any 32,768-partition index, because at 15 to 30 ms the PQ scoring and the 2,000-row refine dominate, not the probe count. So the map's 32,768-partition index costs nothing in recall at nprobes 256 against Lance's own 32,768 index, but a customer whose index is the default would carry a second index for the map, or accept 0 to 3 points lower recall at equal probes.
- **Exact row assignment is worth more than any partition choice on MONET**: recall at nprobes 16 rises from 0.921 to 0.974 and latency falls (fewer giant partitions to scan). On Wikipedia it changes nothing.
- **IVF_RQ's default is 8 bits per dimension in 14.0.3**, about as large as the float16 vectors; it reaches the best recall without refinement but reads 24 to 530 MB per query. **IVF_HNSW_SQ** read 0.7 to 4.5 GB per query here (each query opens 1M-row HNSW partitions that did not fit the cache), so its latency is not usable in this setting.
- **The map's centroid table as a search structure**: on MONET a global 2^18 lookup opening 64 centroids finds 99.0% of the true top 10 in about 80 ms with 9 MB of vector reads; on Wikipedia it needs 1,024 centroids for 97% (870 ms, 36 MB). It answers queries well enough to matter for exploration ("what is near this point"), not as a replacement for Lance's index at 15 ms.

## Not done

- IVF_HNSW_SQ on Wikipedia and LAION, and IVF_RQ on LAION (disk and time; MONET's results already show the read cost).
- The centroid lookup on LAION (no global fine level exists for LAION).
- Latency of the centroid lookups on a quiet machine.
