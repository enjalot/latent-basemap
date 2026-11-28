# 2026-11-20 — Lance index maps (plan-lance-index-maps-20261119), P0 to P6

**Machine:** GSV (shared with the MONET 104M build, which had priority on GPU, CPU and `/data2`)
**Plan:** `latent-labs/guides/plan-lance-index-maps-20261119.md`
**Code:** `gsv:~/code/latent-basemap/experiments/lance_maps_20261119/` (`lm.py` Lance side, `lmg.py` GPU scoring and searches, `maps.py` P1, `inpart.py` P2/P4, `contain.py` P3, `search.py` P5, `report.py` tables, `run.sh` / `launch.sh` / `golane.sh` / `lane.sh` launchers)
**Outputs:** `gsv:/data2/latent-basemap-research/lance-maps-20261119/` (`tables/`, `idx/`, `maps/`, `p2/`, `p3/`, `p5/`, `logs/`, `gpu-ledger.md`, `cpu-ledger.jsonl`, `disk-ledger.md`)
**Environment:** `gsv:/data2/latent-basemap-research/lance-maps-20261119/env` — pylance 14.0.3, lancedb 0.41.0, numpy 2.5.5, pyarrow 26.0.1, faiss-cpu 1.16.0, scipy 1.18.1; `uv pip freeze` sha256 `6b57736611a08e4b11137a98a2f55903a1a0e525ec5e73bb6757b53aed4174e6` (checked by `run.sh` before every Lance step). GPU steps run in the ruler's pinned October env (`envrun.sh`), the cuML env and the cuGraph env, unchanged; they exchange numpy files with the Lance env.
**Records:** `latent-labs/research/campaigns/lance-maps-20261119/`

Times below are UTC (the owner-facing pages use US Eastern).

## Sharing rules applied

- Every GPU stage through the ruler lease (`t2.lease`: fail-closed `wait_gpu_free`, torch capped at 26 GiB), one GPU job of this plan at a time.
- CPU: one heavy CPU lane at a time, 8 threads while the 1-minute load was above 28, else 12 (`run.sh` picks it at launch; every Cost record carries the thread count and the load at start and end). The other run held about 22 cores most of the night, so every timing here is a contended timing unless marked otherwise.
- Every unit `systemd-run --user --collect --nice=10 -p MemoryMax=...`.

## Log

- 02:27 Start. `/data2` 466 GiB free, `/data` 469, GPU 522 MiB used (recall-api), load 32.
- 02:30 Env built (pylance 14.0.3 and lancedb 0.41.0 are the newest releases on PyPI today). faiss-cpu 1.16.0 and scipy added to the same env so that one process can read partitions with Lance and fit e-means / place rows (P2).
- 02:36 Probe on a 262K- and a 2M-row Wikipedia slice: pylance's `create_index` requires `num_sub_vectors` for IVF_PQ; LanceDB's defaults it (dim/16). Partition row lists and PQ codes are readable from `auxiliary.idx` (cross-checked against `VectorIndexReader.read_partition`, 0 mismatches); codes are stored transposed per partition; the codebook tensor is laid out `(M, 256, dim/M)` (decode reproduces Lance's `_distance` to 4 decimals).
- 02:40 Wikipedia Lance table written (94 s, 30.1 GiB, 42 fragments). 02:42 MONET table (82 s, 27.7 GiB, 20 fragments). Physical order = growth half A then half B (seed 20261120), every `_rowid` round-tripped to our row.
- 02:51 Wikipedia default index (LanceDB `create_index(metric='cosine')`): 4,096 partitions, 284 s, 0.57 core-h, 1.21 GB. Only 96.1% of rows sit in their nearest partition.
- 02:57 MONET default index: 2,360 partitions, 286 s, 1.02 GB; 162 empty, largest 260,258 rows; only 76.2% of rows in their nearest partition. Cause found in source: rows are assigned by an HNSW search over the centroids at ef 15 whenever partitions x dim >= 1,000,000 (`LANCE_USE_HNSW_SPEEDUP_INDEXING`).
- 03:13 to 04:00 Seeds s2, s3 (wiki 270 / 203 s; MONET 188 / 180 s; MONET's largest partition 405K and 708K rows).
- 04:00 Scorer validated: it reproduces L2's wiki-minilm reference (95.87 / 85.60 / 66.62 / 43.41 / 22.71, R1 18.86, B15 13.43) and M1's MONET chain (98.74 / 94.84 / 88.09 / 68.80 / 50.50, B15 13.06, share 0.1% 39.69) exactly.
- 04:15 Wikipedia index with exact assignment (`LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled`, otherwise default): 99.995% nearest, but 2,090 s and 6.94 core-h at 12 threads (7.4x the wall, 12x the CPU of the default).
- 05:16 Wikipedia exact check (1,000 queries, flat batch search): Lance found 99.87% of our true top 10 and 99.80% of the top 100 (rank ties at float16); 7.4 s per query on one core.
- 05:24 to 05:55 32,768-partition indexes. Lance's own k-means at 32,768: IVF training 74 s (Wikipedia, 12 threads) and 303 s (MONET, 8 threads); whole builds 349 s / 702 s. With our e-means 2^15 centroids passed in: 274 s / 197 s. MONET with Lance's centroids: 1,790 empty partitions, largest 342K; with ours: 7 empty, largest 22K.
- 05:52 to 06:57 P2 on Wikipedia (default index s1, UMAP top): pass 1 562 s (1.8 core-h, 12 workers), pass 2 3,287 s (11.2 core-h).
- 07:07 **Failure:** P2 on MONET stopped in pass 2: a row whose 8 nearest partitions were all empty partitions (MONET's default index has 162) had no candidate fine centroid. Fix: the row's own Lance partition is always among its candidates (inpart `_pass2`). Lane `cpu4` died with it, and a queued lane that waited on it (`cpu5`) started early; it was stopped after 1 minute of a placement (no outputs kept). Relaunched as `cpu6` in priority order.
- 08:46 The MONET 104M run had no CPU or GPU units running and the load was 7 to 25, so P4 (Wikipedia) was started beside the main CPU lane at 8 threads (main lane 12). Load is checked at each launch.
- 08:54 **Failure:** N3 on Wikipedia (lane `cpu6`) was OOM-killed at its 60 GB `MemoryMax`, 9 minutes into pass 1: `imap_unordered` drains the partition generator eagerly, and N3's slower workers let the table queue up in the parent. The cap held; nothing else was affected. Fix: at most 3 x workers partitions in flight (`inpart.bimap`). The lane's later steps (exact-assignment I1 placements, 20 placements on the 32,768-partition indexes) were relaunched as `cpu6b` at 09:27. The lane monitor did not see it (the lane shell died with the unit); failed units are now checked too.
- 09:34 **Second OOM** of N3 (lane `cpu6b`), same cap: the bounded queue was not the cause. The workers themselves grew to 2 to 12 GB each; each spawned worker ran faiss's OpenMP pool at the lane's thread count (12 x 12 threads). With `faiss.omp_set_num_threads(1)` in the worker initializer and workers recycled every 64 partitions, a 200-partition test held 0.1 GB per worker. Relaunched as `cpu6c` at 10:08.
- 10:14 **Third OOM** (lane `cpu6c`, N3) at 12 workers despite the fixes; relaunched N3 alone at 6 workers (`n3wiki`, workers recycled every 16 partitions): unit memory stayed at about 7 GB anonymous plus page cache. Done 13:58 (3.5 h).
- 11:00 to 13:57 P1 placements on the 32,768-partition indexes and the exact-assignment index (`cpu7`, 6 workers).
- 13:58 Disk reached 309 GiB free: Lance 14.0.3's default IVF_RQ is 8 bits per dimension (`num_bits: 8`), 16 GB on Wikipedia. Its clone was deleted after its search, the MONET IVF_RQ build was dropped from P5, and the 32k indexes' PQ exports were deleted (their I1c maps were done). Back to 331 GiB.
- 14:10 Added P2 on the 32,768-partition index with our centroids (`p2e32k`): P1 showed rows placed directly against those centroids already beat the reference at 400 to 10,000 neighbors on both spaces.
- 14:20 **Coordinator message (owner decision):** the `/data2` floor for this run is now 200 GiB free (was 300); the MONET 104M run is finished (its 39.5 GB reduced-vector copy deleted by the coordinator), so the machine is no longer shared: more CPU threads allowed (nice 10, a few cores left for the owner's services); repeat the timings the report depends on; LAION is worth doing if it keeps `/data2` above 200 GiB. `/data2` 363 GiB free at 14:20.
- 16:10 Load reached 46 with four of this run's lanes (42 threads); the LAION placement lane was stopped mid-step and requeued behind the MONET e32k P2 run, to leave cores for the owner's services.
- 16:31 Load 53 (this run's lanes only). Stopped the IVF_HNSW_SQ build on MONET (lane p5x, 58 min in) to give cores back; HNSW_SQ is rerun alone at the end.
- 17:20 Load 52 again: LAION placement lane stopped and requeued behind P2 fine-40 (laion2d).
- 18:45 Queued the quiet repeats (lane quiet, alone after the LAION P2 run): default and 32,768 Lance builds on both spaces, e-means 2^15 fits, and the IVF_PQ search sweeps, all at 12 threads.
- 19:10 IVF_HNSW_SQ search on MONET took 0.7 to 1.8 s per query (each query reads a 1M-row HNSW partition of the 19 GB index from disk); rerun on 100 queries and three settings.
- 14:25 to 16:36 LAION: Lance table (46.7 GB, 30 fragments), our exact truth (agrees with the SISAP gold standard on 99.97% of the top 100), default index (3,707 partitions, 97.5% in nearest), e-means 2^15 (1,444 GPU-s, feeder-bound under load), indexes with our centroids (unit and rescaled) and Lance's 32,768.
- 15:12 MONET IVF_RQ (default 8 bits, 15.3 GB) built, searched, dropped. 18:24 MONET IVF_HNSW_SQ (19.2 GB, 18 partitions, 2,469 s) built; its first search sweep failed (`ef` must be >= k), the second read 0.7 to 4.5 GB per query and was cut to 100 queries; dropped 19:28.
- 15:42 The e-means 32,768 P2 run on Wikipedia had finished both passes but failed placing queries (a query's nearest partition is empty); recovered from its saved outputs (`inpart.finish_queries`).
- 17:55 Fine level at one per 40 rows (Wikipedia, e-means 32,768): +1.0 at 15, −3.2 at 100.
- 19:21 LAION P2 (N1x on e-means 32,768) done: 92.2 / 86.0 / 76.6 / 53.4 / 31.0.
- 19:29 to 20:14 Quiet repeats alone: default and 32,768 builds, e-means fits, IVF_PQ search sweeps (`p5/*/*-quiet.json`).
- 20:20 G12 report written (`research/campaigns/lance-maps-20261119/g12-report.md`). GPU 8.7 stage-hours, about 270 CPU core-hours (systemd accounting, failures included), `/data2` 269 GiB free, no unit of this run running.

## Q25 (plan-q25-finest-centroid-network-20261120), started 2026-11-20 4:27 PM Eastern

- Outputs `gsv:/data2/latent-basemap-research/ruler-20261109/q25/` (GPU ledger `q25/gpu-ledger.md`); code `experiments/ruler_20261109/q25.py` (part A) and `experiments/lance_maps_20261119/q25l.py` (Lance arm). One seed (42) everywhere.
- 21:27 Pilot on a 262,144-centroid MiniLM slice (graph, 2,000-update fit, positions): passed. Row placement path proven by reproducing the flat 2^21 layer on a 262,144-row block exactly (max difference 0.0).
- 21:28 A1 (MiniLM 2^21) launched: graph 2,097,152 rows in about 140 s under the cap; fit next. 21:30 Lance MONET lane launched (it waits for the lease).
- 21:44 B3 prepared: refitted fine centroids inside the partitions optimize created (MONET 16 split into 90, 12,160 new fine centroids; Wikipedia 13 into 67, 11,416); B3 lane queued after the Wikipedia Lance lane.
- 10:46 A5 (OpenAlex 18.27M, Q19's build) queued after B3: forecast after B3 about 15 GPU-hours used, A5 about 3.1 more (ceiling 20).
- 12:40 Owner decision (coordinator): seeds 2 and 3 of the small-network top (and UMAP tops 1, 2) on both Lance spaces first, then OpenAlex with the chain (Q22) and Q25, then the OpenAlex corpus bookkeeping; GPU ceiling raised to 24 h. OpenAlex lane stopped after 2 min of its fit to run the seeds first. topmap proven: with UMAP s0 it reproduces P2's fine positions (max diff 9e-16) and rows (0.0).
- 14:00 Coordinator: a second agent (units trainers-*, outputs under centroid-trainers-20261121/) now shares the machine with lower priority; staging stays by path; /data2 floor 200 GiB with both writing.
- 14:10 MONET seeds scored (three-seed mean ± spread): small-network top 98.5 / 96.1 / 91.2 / 72.3 / 55.8, UMAP top 98.5 / 96.1 / 91.1 / 68.7 / 49.1; spreads ≤ 0.4 to 2,000 and ≤ 0.8 at 10,000, so the network top's far-range lead is real. OpenAlex corpus bookkeeping done (CPU): the 18.27M is 14.6% of the 125.1M searchable works, all from the uniform pool, fields equal to the pool, years older than the full corpus.
- 14:28 Owner decision: PAUSE Q25 for the centroid-trainer benchmark. Wikipedia seed-43 fit finished; the seeds lane then stopped at the new `q25/PAUSE` guard (seed 44 not started); the waiting OpenAlex lane was stopped. Verified: no lance-* units, only recall-api on the GPU, lease free. Nothing deleted. GPU used 16.04 h of 24. Resume: `gsv:/data2/latent-basemap-research/ruler-20261109/q25/RESUME.md`.
- 2026-11-22 06:21 Resumed (coordinator: benchmark timed runs done). The lane gate now waits for the benchmark's `timed.lock` and the 1-minute load ≤ 28 before every CPU step (GPU-only steps are marked `!` and skip the lock), and stops if `/data2` < 155 GiB. Wikipedia seed 44 fitted 06:54 (0.471 GPU-h). The placements waited behind about 7 hours of the benchmark's back-to-back index builds; to use the time, the OpenAlex 2^15 level (66 s) and the Q25 fit ran first: resumed from update 2,658, done 11:02 (3.117 GPU-h). `q19.wide`'s cKDTree workers=16 capped to 12 from q25.py.
- 14:48 to 15:59 Wikipedia seed placements and score (0.220 GPU-h). Three-seed small-network top 91.7 / 84.5 / 72.2 / 54.1 / 29.7, UMAP top 91.9 / 84.5 / 72.4 / 53.4 / 27.0.
- 15:59 to 17:14 OpenAlex: chain world, chain placement and score, Q19 refs at 10,000, Q25 placement and score, per-level error. Q25 − chain −1.7 / −11.4 / −10.1 / +2.9 / +3.3; topic agreement at 2,000 +2.0. Q25 complete; lease released; no lance-* unit remains. GPU 19.87 of 24 h, CPU about 58 of 60 core-h.
