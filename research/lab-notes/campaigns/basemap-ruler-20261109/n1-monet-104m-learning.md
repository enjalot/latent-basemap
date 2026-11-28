# N1: a map world of all 103.6M MONET images

**Why.** The plan `guides/plan-monet-100m-world-20261119.md` builds one map of the whole MONET corpus the way the 69.7M working build is built, with the hunt prototype's three world levels, and tests how a new image is placed. It was approved on 2026-11-19 with every default: 128px thumbnails for hosting, finest level 2^20, about 150 containers and 2,048 sub-containers, refitted centroids, and the existing N6 network as the top.

**Run.** 2026-11-19 1:24 PM to 2026-11-20 about 1:10 AM Eastern. Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/n1.py` (N0 to N9), `n_urls.py` (N10b), `n13.py`, lanes `n_gpu.sh`, `n_cpu.sh`, `n_cpu2.sh`. The lab side is `gsv:~/code/latent-hunt-lab/pipeline/cluster/monet_world104.py` and `proto/cluster/build_monet_aux104.py`. Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/n/monet-104m/`. GPU ledger: `gpu-ledger.md` there.

Every GPU step took the lease, under the fail-closed wait and the 26 GiB torch cap.

## N0: inputs and storage

- **PCA-768 stores that already existed** cover 78,016,423 rows:
  - the 69,722,800 clean references (Q3's head plus H2's staged tail, in role order);
  - M1's copy of the 19,334,153 kept pool rows, 11,040,530 of which are also clean references.
- At most 25.8M rows had no PCA-768: 36.9 GiB, against the plan's "up to 130 GB".
- **Forecast:** 74.4 GiB new in all (N10's bundles taken at the plan's 9 GB, to be forecast again).
- **Free at the start:** `/data2` 539 GiB (floor 300), `/data` 469 GiB (floor 400; nothing large is written there), `/` 75 GiB.

**Storage order.** The 69.7M store is in role order, a random permutation of global rows. Reading the world in global order would turn every pass into random reads over 159 GB, more than RAM holds, and a sorted copy would break the 160 GiB ceiling. So every per-row array is in storage order:
- segment A: clean references, role order;
- segment B: kept pool rows outside A, pool order;
- segment C: everything else, global order.

Each pass then reads its stores almost sequentially. `rows.npy` maps a position to its global MONET row (pool-20m then pool-complement-88m, as `vector-sources.json`), and the bundles carry global rows.

## N1: rows and roles

- **Dropped by identity before any vector was read: 67,075 rows** (M1's C1 rule over all rows):
  - every row of a universality role of kind heldout, sealed_metadata_only or fitted_rotation;
  - the evaluation queries, and the benchmark's dev and test queries with their identity components;
  - every row sharing an identity component with any of these.
- M1 counted 67,072 held rows; the 3 extra rows share a component with one. The pool rows kept here are exactly M1's 19,334,153.
- Complement identity was checked on every 97th row: 870,845 ids, 0 mismatches.
- **Kept: 103,749,675.**
- **New images:** 100,000 kept rows drawn uniformly (`default_rng(20261119)`), out of every fit and map. 67,140 are in A, 8,013 in B and 24,847 in C.
- **World: 103,649,675 rows** (A 69,655,660, B 8,285,610, C 25,708,405). 33,994,015 world rows are outside the clean references: the rows the 69.7M centroids never saw.
- **Queries:** 4,096 development queries, uniform over world positions; they stay in the world, as in M1. No sealed set was opened.

## N2: PCA-768 for the rows with none

- 25,733,252 rows (segment C and the 24,847 new images in it) went through the frozen PCA, using M1's C2 operation: 20,000-row padded GEMM at 4 BLAS threads, unit norm, float16.
- **Every row's bytes match the registered BLAKE2b digest: 0 mismatches.**
- 269 s on 6 processes; 39.5 GB (`pca768-c.f16.npy`). It can be deleted or archived once the world is accepted.

## N3: centroids

Spherical e-means, 3 epochs, streamed in H2's block order, on all 103,649,675 world rows:

| Level | Centroids | Rows per centroid | Wall (GPU) | Peak GPU memory |
| --- | ---: | ---: | ---: | ---: |
| 2^20 | 1,048,576 | 99 | 3,080 s | 16.4 GB |
| 2^18 | 262,144 | 395 | 819 s | 4.4 GB |
| 2^15 | 32,768 | 3,163 | 652 s | 1.2 GB |
| q10 (one per 500 rows) | 207,299 | 500 | 679 s | 3.7 GB |

## N10b: original URLs and whether they resolve

- **Complement URLs pulled** from `hf:jasperai/monet`: 8,865 shards, 84,471,903 rows, 73,141,860 with a URL. 3.93 GB of parquet, 20 minutes on 8 workers, 0 failed shards.
- Each shard's row count was checked against the 256px thumbnail store's shard.
- Output: `gsv:/data2/monet/pool-complement-urls/`, beside the pool's table, same columns (`local_row`, `url`, `width`, `height`).
- **Coverage:** with the pool's 16,852,836, 89,994,696 of 103,816,750 rows carry a URL (86.7%). The rest are synthetic sources, for which 384px is the largest image that exists.
- **Resolve check:** 10,000 URLs drawn uniformly over rows with a URL. One HEAD each, then one GET if the HEAD failed; 15 s timeout, 16 at a time, generic client name.
  - **76.6% resolve** (2xx or 3xx), and **74.4% return an image content type**.
  - Failures: 885 × 404, 639 network errors, 438 × 403, 80 disconnects, 61 × 410, the rest scattered.
  - The commonest hosts are `i.pinimg.com` and Flickr's static farms.
  - Record: `n/monet-104m/urls-resolve.json`.
- **So a "full size" button would work for about three in four crawl images today.** It needs a fallback to the 128px or 256px thumbnail for the rest, and for every synthetic image.

## N4: search

One exact float32 pass per job, TF32 off, all under the lease:
- **truth:** each query's exact top 0.1% (103,649 rows, own row excluded), plus a 65,536-bin cosine histogram for its top-1% threshold;
- **every row:** top 15 at 2^20, top 1 at 2^18, 2^15 and q10, and its N6 position;
- **Q10 stream:** per query and q10 centroid, the count of the query's top-0.1% rows;
- **graphs:** centroid graphs between levels.

Times: truth 3 minutes; the 2^20 pass 2.3 GPU-hours (87 s per million rows); the rest 31 minutes.

- **A failure and its cost.** The first run's last step failed with an ordinary out-of-memory error under the 26 GiB cap, with 19.7 GB of the card free: the 2^20 centroid graph was asked for in 16 GiB blocks.
  - The 2^20 ids, top-1 cosines, network positions and truth had been flushed and were checked complete. They were kept.
  - The 2^18, 2^15 and q10 assignments and the Q10 counts were in memory and were lost.
  - `search_rest` redid them in 31 minutes, with every block capped at 2 GiB and results saved before the graph step. Cost of the failure: about 0.5 GPU-hours.
- **Checks.** 424,546,416 top-0.1% rows counted against 424,546,304 expected (112 ties at the threshold). No empty centroid at 2^15 or q10, 3 at 2^18, 121 at 2^20.

## N5: the map

- **Chain c20-18-15.** N6 (H2's network, unchanged) positions the 2^15 centroids. Then 2^18 is placed against its 15 nearest 2^15 and 2^20 against its 15 nearest 2^18, at radius 0.45 (J1's step).
- **Rows:** every world row against its exact 15 nearest 2^20 centroids by `micro_source10`.
- **Cost:** 1,883 s on 12 processes (the chain itself 79 s). The layer is finite for all 103,649,675 rows (`map/layer.f32.npy`).
- **Lab frame:** `map/coords3d.f32.npy` uses `robust_percentile_cubify` (0.1 to 99.9, 2% pad), as M1.

## N6: client file

I1's pq64-d50 at 2^20:
- a pq64 codebook trained on 500,000 world rows;
- the 2^20 centroids' codes (67.1 MB), chain positions (12.6 MB), codebook (0.8 MB);
- float16 vectors for the rerank (1.61 GB, about 77 KB fetched per lookup).

Same sizes as the 69.7M build's client: 80.5 MB file. Files: `n/monet-104m/client-k20/`.

## N8: new images

Placed through the client path only: pq64 shortlist of 50, float16 rerank to 15, `micro_source10`. Compared with exact placement (the exact 15 nearest centroids, float32), on the same map.

| Test | Rows | Exact 15 found by the lookup | Same nearest centroid | Within one centroid gap of the exact position | Distance, median / 90th / 99th percentile (map units; span about 49 x 78 x 65) |
| --- | ---: | ---: | ---: | ---: | --- |
| **100,000 held-out rows, this build** (never fitted, never placed) | 100,000 | **76.8%** | 88.9% | **89.2%** | 0.00001 / 0.0009 / 0.80 |
| **The rows the 69.7M centroids never saw, old 69.7M file** (H2's 2^20, I1's pq64, the working chain) | 33,994,015 | **76.9%** | 88.9% | **89.2%** | 0.00001 / 0.0009 / 0.83 |
| The 4,096 queries (world rows), this build | 4,096 | 76.3% | | | |

- **A new image lands where it belongs nine times in ten.** Half land on the exact position to within 1e-5. The other one in ten lands more than one centroid gap away, because the shortlist missed its nearest centroid. Its 99th-percentile miss is 0.8 map units, about 1% of the map's span.
- **The old file places the 34M unseen rows exactly as well as the new build places its own held-out rows.** Growing the collection by half does not wear the lookup out; the 64-byte code is what sets the 77%.
- For comparison, I1 measured 76.8% on the 69.7M build's development queries with the same pq64-d50.

## N7: scores (4,096 development queries, own row excluded)

The wider score is the share of the k nearest map rows that are in the query's true top 0.1%. The shares are the strict ones from L1: the true top 0.1% (or 1%) found within the map's nearest 0.1% (or 1%). The 69.7M rows are L1's scores of the working build and of N6 alone, on that build's development queries.

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **104M chain, client path (pq64-d50)** | **99.5** | **98.1** | **93.5** | **84.9** | **68.5** | 39.7 | 35.7 | 9.5 |
| 104M chain, exact query placement | 99.6 | 98.2 | 93.5 | 85.0 | 68.6 | 39.6 | 35.6 | 10.2 |
| 104M, N6 alone | 77.9 | 77.9 | 77.7 | 77.0 | 73.7 | 46.0 | 38.3 | 1.1 |
| 69.7M working build (c20-18-15, d50) | 99.4 | 97.2 | 91.4 | 81.7 | 64.7 | 39.9 | 36.2 | 11.3 |
| 69.7M, N6 alone | 77.3 | 77.4 | 77.1 | 76.0 | 71.2 | 46.2 | 39.0 | 1.3 |

- **The near and middle range hold, as the plan expected.** At 15 the score is 99.5, against 99.4 at 69.7M.
- **The fixed-k depths read higher here** (+0.9 to +3.8 at 100 to 10,000). Part of that is size: the true top 0.1% is 103,649 rows here against 69,722, so k = 10,000 is a smaller share of it. The shares are measured at a fixed share of the collection, and they are level with the 69.7M build (−0.2, −0.5).
- **Fine detail falls a little,** as expected at 99 images per centroid against 66: B15 9.5 (exact 10.2) against 11.3.
- **The client path costs almost nothing:** within 0.1 point of exact placement everywhere except B15 (−0.8).
- **The far range is still the network's.** N6 alone beats the chain at 10,000 (73.7 against 68.5) and on both shares, as at 69.7M.
- **GPU:** 0.66 hours for the passing run. Two earlier attempts failed and are counted:
  - one hit the torch cap at once (a 9.3 GiB distance block);
  - one finished its three map passes, then failed on a key bug in the 1% stream with the per-query results only in memory. Its means matched the final run.

  The code now saves each pass as it ends and was proven on a 12M-row slice before the final run.

## N9: the world

**Containers.** Q10's Leiden (CPM over the 207,299 q10 centroids' similarity-weighted 15-NN graph, mass as node size, F4's balance rule), then I4's nested level 2 inside each container, as M1's C5. CPU, 2 h 47 min.

| Set | Groups | Median images | Largest | Smallest | True 15 in the query's group | Top 0.1% in the query's group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leiden ~150 (`labels-l1`) | 146 | 684,700 | 1,668,284 | 186,797 | 90.8% | 67.5% |
| Leiden nested ~2,048 (`labels-l2`) | 2,078 | 46,100 | 200,288 | 288 | 81.9% | 31.8% |
| (flat Leiden ~2,048, for comparison) | 2,161 | 44,066 | 112,195 | | 82.5% | 31.9% |
| (k-means over centroids, 150 / 2,048, seed 0) | 150 / 2,048 | 616,557 / 45,202 | | | 88.2% / 81.2% | 65.4% / 35.5% |

- Leiden keeps more of a query's true 15 in its container than k-means (+2.6 at 150, +0.7 at 2,048), as at 19M and 69.7M.
- **Not run: Leiden seed 1** (the stability check). At this size one Leiden run takes 4 to 20 minutes and a seed needs about 15 runs. It was dropped for wall time, and the world uses seed 0, as M1's did.
- A sub-container holds about 46,000 images (9,000 in the 19.3M world), as the plan's D3 said.

**Leaves** (M1's C6 rule: a leaf is a sub-container's share of one centroid; leaves over 4x the mean are split by spherical k-means, those under a quarter are merged):

| Leaves | Count | Median images | Largest | Images in leaves over 300 | Small fragments merged / giants split | Leaves with no picture |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 2^18 (`leaf-18`) | 293,287 | 294 | 2,810 | 71.6% | 1,922,347 / 2,393 | 0 |
| 2^20 (`leaf-20`) | 1,145,357 | 77 | 844 | 2.6% | 3,411,368 / 2,818 | 1 |

- Pictures are the 8 members nearest each leaf's mean vector among rows with a thumbnail. 159,386 world rows have a zero-length span in the 256px store and are never pictures. One 2^20 leaf has only such rows, so it has no picture.
- **Most merges land in the sub-container's largest leaf** (1.85M of 1.92M at 2^18, 3.17M of 3.41M at 2^20), because a fragment's neighbouring centroid usually has no leaf in the same sub-container. Those leaves become the giants that are then split.
- Each leaf set took 94 minutes. Most of it was random reads of the giants' members, slowed by a reader bug that re-read an 830 MB index from disk on every gather; it is fixed for later steps.

**Travel** (C8, on this map):
- About ~150: median travel 0.31 container spacings; **31.1% of images beyond one spacing**; 68.6% home.
- About ~2,048: median 0.50; 33.5% beyond; 58.9% home.
- About a third of images sit far from their container's centre, as the plan expected from the 19.3M and 69.7M maps.

## N10: bundles for the prototype

`world-monet-104m-leaf18` and `world-monet-104m-leaf20` (`gsv:/data2/hunt-lab/cluster/`), built by `pipeline/cluster/monet_world104.py`. It is the v1 recipe of `monet_world.py`, unchanged, with these differences:
- the bundles carry global MONET rows;
- thumbnails come from the full 256px store through the global key;
- vectors are this build's, and CLIP-512 comes from the pool or the complement.

Sidecars come from `proto/cluster/build_monet_aux104.py` (refs, voxel shells, faces, map points) and the lab's own `build_hull.py` (shrink-wrap shells).

| World | Containers | Sub-containers | Leaves | Pictures (tiles) | Leaves with no picture | Bundle | Sidecars | Build (12 workers) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| leaf18 | 146 | 2,078 | 293,287 | 1,172,995 | 0 | 2.1 GB (atlas 1.06 GB) | 1.7 GB | 47 min |
| leaf20 | 146 | 2,078 | 1,145,357 | 4,578,649 | 1 | 5.0 GB (atlas 4.15 GB; shares leaf18's mosaics) | 1.7 GB | 14 min |

- 4 pictures per leaf on both worlds (the plan allowed a cap; it was not needed).
- 159,386 images have no thumbnail (zero-length span) and are never pictures. Their refs carry length 0, exactly as many as the store's failed decodes among world rows.
- Twins: the same container id in the other leaf size, so the J key switches leaf size in place. There are no twins with the 19.3M worlds, which hold different rows.
- **Build-time fixes (records only, no recipe change):**
  - The serial per-container loop for sub-world mosaics was about 4.5 minutes per container (about 11 hours). It now runs in parallel, with the top level's per-container statistics computed in workers.
  - Random reads of the memory-mapped vectors and CLIP vectors pulled about 128 KB per 2 KB row through readahead; they are now marked `MADV_RANDOM`.
- Registered in the prototype at the end of the world list (`BUNDLES`, `MONET_WORLDS`, `BUNDLE_SHORT`), so existing keys keep their numbers. The default world is unchanged.

## N11: check on studio (Chrome on Metal, 2026-11-20 12:50 AM Eastern)

Top level, the largest container (6, 1,668,284 images, 37 sub-containers), the smallest (139, 186,797 images, 4 sub-containers), and each one's largest sub-container, at both leaf sizes. Download sizes come from the prototype's own byte counter.

| | leaf18 | leaf20 |
| --- | ---: | ---: |
| Top level before flight (top.json, atlases, shells, map points) | 6.7 MB | 6.7 MB |
| Entering the largest container | 0.97 MB | 1.29 MB |
| Entering the smallest container | 0.12 MB | 0.15 MB |
| Entering a sub-container (96K / 91K images) | 2.33 / 2.75 MB, 251 / 191 leaves | 4.42 / 3.94 MB, 1,011 / 801 leaves |
| Frame rate (top, container, inside a sub-container) | 58 to 60 fps | 60 fps |

- **Every step works** at 60 fps (one 58 sample at a leaf18 top level).
- The only console errors are 404s for `names.json` (MONET worlds have no names layer, as with the 19.3M worlds) and `favicon.ico`.
- **Against the plan's estimates:** about 5 MB before flight (measured 6.7, including the new shrink-wrap shells), about 0.8 MB per container (0.12 to 1.29) and 1 to 3 MB per sub-container (leaf18 2.3 to 2.8, leaf20 3.9 to 4.4: higher, because a 2^20 sub-container has 800 to 1,000 leaves).
- Screenshots: `gsv:/data2/hunt-lab/cluster/shots/monet104/`.

## N13: R2 publication, dry run

Nothing was uploaded and nothing in latent-craft, the bucket or credentials was touched. `n/monet-104m/r2-dryrun.json` and `r2-filelist.tsv` (49,017 files, proposed keys under `monet/` in the latent-craft bucket).

| Group | Files | GB |
| --- | ---: | ---: |
| Bundle leaf18 | 9,045 | 2.18 |
| Sidecars leaf18 | 4,136 | 1.67 |
| Bundle leaf20 (2,371 shared files counted once) | 9,935 | 5.32 |
| Sidecars leaf20 | 4,136 | 1.70 |
| Lookup file (pq64 client at 2^20) | 5 | 1.69 |
| Original URLs, complement (parquet + per-shard meta) | 17,730 | 3.93 |
| **New, required** | | **16.49** |
| (Original URLs, pool, already published per the plan) | 4,030 | 0.90 |

- **16.5 GB against the plan's estimate of about 11 GB.** The difference is mostly the sidecars (3.4 GB, not in the estimate) and the larger 2^20 bundle. At $0.015 per GB a month that is about $0.25.
- **Every file is under 1 GiB except the lookup's `vectors.f16` (1.61 GB)**, which is listed with a planned split into 3 parts of 512 MiB. The largest bundle file is 2.0 MB.
- **Thumbnails:** every one of the 103,649,675 rows in each world exists in the live 128px manifest, at the same `(shard, local row)`. The manifest's row count per shard equals the 256px store's on all 10,880 shards. The bundles can point at the 128px store as they are; the prototype's refs (byte ranges into the 256px blobs) would be rebuilt from the 128px offsets file at upload time.
- Stopped here for the owner, as the plan says.

## Resources

- **GPU:** 6.92 of 8 GPU-stage hours (`gpu-ledger.md`), failures included. Three steps failed and cost about 1.6 hours together:
  - the search's graph step (16 GiB block; 0.5 h of work lost);
  - two score attempts (a 9.3 GiB block, then a key bug after three map passes; 0.6 h lost).

  All three were my code. The fixes are committed, each failure was an ordinary out-of-memory or Python error under the 26 GiB cap, and the card never ran short. The plan's forecast was 4.5 hours.
- **CPU:** about 75 of 100 core-hours, estimated from step wall times and threads (no per-unit ledger). The largest items are the two leaf passes (about 35), the GPU steps' feeders (about 10), N10 (about 10), placements (about 11) and containers (about 3).
- **Storage:** about 85 GiB new of 160:
  - `n/monet-104m/` 71 GiB, of which the PCA copy is 37 GiB and can be deleted or archived;
  - bundles 7.1 GiB, sidecars 3.4 GiB, complement URLs 3.8 GiB.

  Free at the end: `/data2` 354 GiB (floor 300; a second run was writing in parallel), `/data` 469 GiB (floor 400; nothing written there), `/` 75 GiB.

## Not run, and why

- **Leiden seed 1** for containers (stability check): wall time, at 4 to 20 minutes per Leiden run at 207K centroids.
- **Uploading anything** (N13 is a dry run).
- **The placement service for real new pictures:** it needs the DINOv2 ViT-g encoder and is out of the plan's scope.
