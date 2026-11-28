# 2026-11-21 — Centroid trainers benchmark (plan-centroid-trainers-benchmark-20261121)

**Machine:** GSV (Ryzen 9 9950X, 16 cores / 32 threads, RTX 5090). Shared with the Q25 run (paused from about 14:20 UTC on 2026-11-21 until the timed runs ended at 06:20 UTC on 2026-11-22) and, from 2026-11-22, a local-placement benchmark.
**Plan:** `latent-labs/guides/plan-centroid-trainers-benchmark-20261121.md` (amended from `guides/review-centroid-trainers-benchmark-20261121.md`)
**Code:** `gsv:~/code/latent-basemap/experiments/centroid_trainers_20261121/` — `ct.py` (spaces, samples, ledgers), `train.py` (one run of one arm), `timed.py` (quiet gate, 0.1 s monitor, queue), `lance_harness/` (Rust binary calling lance-index's own `train_kmeans` at the PR commit), `evalg.py` (GPU measures), `idx.py` + `lm_export.py` (search), `maps.py` (I1), `n1x.py` (the Lance run's N1x / containers code, reused unchanged through a mirror folder), `report.py`, `quick.py`, `run.sh`, lanes `lane_*.sh`, `build_*.sh`
**Outputs:** `gsv:/data2/latent-basemap-research/centroid-trainers-20261121/`
**Record:** `latent-labs/research/campaigns/lance-maps-20261119/trainers-learning.md`

Times are UTC here.

## Pull request build

- 13:57 `lance-format/lance` PR #11300 (`jja725:codex/e-means`) fetched; head `0ff3c113471dd115621a17a87ac0083f093997f7`, merge base `30e038a05c8b` (15.0.0-beta.25). Diff read before building: 12 files, all k-means / IVF training, its Python and Rust bindings, docs and tests; no build scripts, no network or file access added. Pre-existing upstream build scripts only (lance-linalg's C kernels).
- 13:58 Rust 1.98.1 (the repo's pin) installed under the output folder (`RUSTUP_HOME`, `CARGO_HOME`, `CARGO_TARGET_DIR`, `TMPDIR` there; `buildenv.sh`).
- 14:14 The PR's own native e-means unit tests: `cargo test --release -p lance-index --lib -- e_means`: **14 passed** (13 min 36 s build).
- 14:18 `lance_harness` built against the PR checkout's `lance-index` (unmodified): every Lance arm (L-h, L-hr, L-flat, L-em) is trained by Lance's `train_kmeans` on the sample streamed in, with the IVF build path's parameters.
- 14:18 Python package: maturin's pip detection failed in the uv venv; deferred so as not to load the machine during timed runs.
- 2026-11-22 06:20 to 06:51 Python package rebuilt (`maturin develop --release --uv`; `protoc` from the `protoc-wheel-0` Python package, needed by datafusion's substrait build); pylance 15.0.0-beta.25 from the PR. The PR's Python e-means tests (`test_indices.py -k e_means`, with pytest-xdist for the repo's conftest): **13 passed**.
- Checks for a public hierarchical e-means in lance-format/lance (PRs, issues, branches mentioning e-means): none at 13:57 on 2026-11-21 (only #11300 and its issue #11299). Second check 2026-11-22 07:32 UTC: still none (only #11300, unchanged since 2026-11-21 06:24 UTC, and #11285 on float16 overflow).

## Timeline

- 13:54 Start. `/data2` 247 GiB free, `/data` 469, load 12 (Q25 placements), GPU free 31.6 GB.
- 14:05 Samples: held-out 1,000,000 rows per table; 256 rows per centroid (1,048,576 / 8,388,608 / 16,777,216 rows at 4,096 / 32,768 / 65,536; every non-held-out row at 262,144), seeded random order.
- 14:10 First timed queue (4,096). 14:20 owner decision: this run takes priority; Q25 paused.
- 14:40 Owner's review received; queues stopped (one 32,768 L-hr run was in progress and finished). Harness rebuilt with in-trainer start / end marks, 0.1 s sampling, a 3 s busy-core gate; controls (`-b0`, `fem-l2`), the epoch / refinement sweep, 65,536, the both-ways evaluation, the new search measure, three UMAP seeds and the N1x test added. See the learning page for the item-by-item response.
- 15:55 4,096 findings: on MONET, L-hr and L-flat lower the quantization error's cosine (0.7258 to 0.7095 and 0.7134); traced to Lance's approximate (HNSW) assignment inside k-means. Exact-assignment controls (`-x`) added: L-hr-x 0.7389, L-flat-x 0.7486.
- 16:41 This run's own GPU evaluation (about 1.4 cores of data reads) found to slow hierarchical timed runs by up to 17% (L-h at 32,768: 6.9 s quiet, 8.1 s overlapped) although under the first 6-core validity line. Gate and validity line tightened to 1 core; the 56 runs that saw more than 1 core of other load re-timed; evaluation thereafter only under `timed.lock`.
- 17:30 (coordinator's check) O-emp runs were failing the 1-core line from an accounting leak: the monitor summed live threads, so exited threads of O-emp's per-cell thread pools moved about 1.1 cores into "others" (median monitor 9.57 cores against the trainer's own 10.64). Fixed: process-level utime + stime (accounting 3); O-emp now matches its own figure within 1 to 3% and others fell to 0.2 to 0.4. The short-run rule (judge runs under 5 s on quiet samples before and after) had been written to the file after the queue process loaded it; both are in force from 17:31.
- 20:58 MONET 65,536 found to have run in float16 (the 40 GiB size switch); re-timed in float32 (L-h 585 s float16 against 48.8 s float32). The float16 regime is now only 262,144 on Wikipedia and MONET.
- 23:18 Wikipedia 262,144: L-h 754 s, L-hr 2,338 s (float16).
- 2026-11-22 00:48 MONET 262,144 L-hr: 181,861 of 262,144 centroids returned all-zero (assert caught; set aside). Diagnosis in `diag/zero-centroids.md`. A queue restart at 04:43 retried it by mistake (34 minutes): 145,409 zero centroids.
- 01:46 Disk: output folder at 33 GiB (ceiling then 25): removed the Rust target directory (4.1 GiB), extracted crate sources (1.0 GiB), the centroid sets of 79 invalid or superseded timed runs (1.1 GiB; their timing records kept), and rewrote 294 evaluated non-primary centroid sets (seeds 1 and 2, sweep points) as float16 (4.4 GiB saved; measures were taken on the float32 output). The owner then raised the ceiling to 45 GiB and asked to keep results; nothing else of that kind was deleted.
- 02:30 to 06:20 Flat CPU arms at 32,768 (one seed): epoch 1 of L-em, F-em, F-em-l2 on all three spaces; epoch 3 of F-em on Wikipedia and MONET. L-em and F-em-l2 epoch 3 dropped (CPU ceiling); the MONET 32,768 L-hr exact-assignment control stopped after 6 minutes (its two exact passes would take about 100 minutes).
- 06:20:04 Last timed run; `TIMED-RUNS-DONE.txt` written.

## Invalid runs

81 of 488 timed runs invalid (407 valid stand): 56 overlapped this run's own GPU evaluation (retroactive, after the 17% slowdown was measured), 18 O-emp runs under the leaking thread accounting, 4 background spikes above 1 core (owner's services, a web build), 1 MONET 65,536 float16 run, 2 MONET 262,144 L-hr runs that returned zero centroids. Wall time in invalid runs about 1.8 hours. Details and the rules in force: learning page, "Invalid runs".

## Resources

GPU 4.76 stage-hours (ceiling 5); CPU about 119 core-hours from systemd's accounting of every trainers-* unit (ceiling 250); output folder 35 GiB at the end, 46 GiB at the peak (12:10 UTC, about 30 minutes over the 45 GiB ceiling while an N1x run and the first map layers coexisted; working files dropped), 33 GiB at 01:46 UTC against the then 25 GiB ceiling; /data2 lowest 193 GiB free; /data untouched (469 GiB). GPU free memory never under 9 GB in minute samples; no nvidia_uvm / soft-lockup / general-protection kernel line.

## After the timed runs (2026-11-22)

- 06:20 to 07:46 GPU evaluation of the new 32,768 sets, rescaled partitions, 15 nearest centroids for I1, UMAP tops (30), the remaining 262,144 sets (under timed.lock), all behind the resumed Q25 run's lease.
- 06:51 to 14:47 27 IVF_PQ indexes, one at a time under timed.lock, each read back (0 rows outside their given partition) and deleted after its recall. Two first attempts failed on a record-writing bug and one on pylance 14.0.3 panicking when a PQ codebook was passed back in (fixed: each index trains its own PQ).
- 09:38 to 14:57 Paired N1x test (L-hr and O-gpu, both spaces; the Lance run's inpart / lmg / contain code through `lm-mirror/`), 6 workers at nice 10; containers by Leiden seeds 0 and 1.
- 11:47 to 17:36 I1 maps: 30 placements (5 sets x 3 UMAP seeds x 2 spaces), 8 processes at nice 10, scored on the GPU and the layers kept as float16.
- MONET search latencies after 09:38 were measured beside the N1x and map lanes; recall unaffected.
