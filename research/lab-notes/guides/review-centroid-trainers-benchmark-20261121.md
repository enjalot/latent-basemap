# Review: Centroid Trainers Benchmark Plan & Harness

**Reviewed:** 2026-11-21
**Target plan:** `latent-labs/guides/plan-centroid-trainers-benchmark-20261121.md`
**Target harness:** `latent-basemap/experiments/centroid_trainers_20261121/`
**Status at review time:** `4,096` queues (`q1-4096-py.txt`, `q2-4096-lance.txt`) running under `/data2/latent-basemap-research/centroid-trainers-20261121/`.

This review flags methodological confounders, evaluation flaws, and harness bugs found by inspecting the plan, the experiment scripts, PR #11300's Rust implementation (`e_means.rs`, `kmeans.rs`, `ivf.rs`), FAISS `NumpyEmeans`, and the live `timing.jsonl` output. **Address the P0/P1 items before launching the `32,768` and `262,144` queues** to avoid OOMs, budget overruns, or confounded comparisons.

---

## P0 — Must Fix Before `32k` / `262k` Runs

### 1. `balance_factor` is confounded across trainer arms
- **Where:** `train.py` L43, L138; `e_means.rs` L209; `ivf.rs` L3695; `python/src/utils.rs` L152–156.
- **Issue:** `lh`, `lhr`, and `lflat` run with `--balance 1.0`, whereas `lem` (errors if `balance_factor != 0.0`), `fem`, `oemp`, `ogpu`, and `lhrel` (`lance.util.KMeans` uses `KMeansParams::default()` where `balance_factor = 0.0` and is unseeded) all run with **zero balance penalty**.
- **Impact:** Comparing `lh`/`lhr` against `lem`/`fem`/`oemp` on quantization error (QE) and Gini conflates *clustering algorithm* with *explicit balance penalty*. It also means `lhrel` vs `lh` does not cleanly isolate `pylance 14.0.3` vs PR #11300 (they differ on `balance_factor`, seeding, and version simultaneously).
- **Fix:**
  - Add an `lh-b0` arm (`--mode hier --balance 0`) — and optionally `lhr-b0` — at `4,096` and `32,768` so *algorithm*, *refinement*, and *balance penalty* are cleanly separated.
  - Note explicitly in the report that `lhrel` runs unseeded with `balance_factor = 0.0`, while `lh`/`lhr`/`lflat` run seeded on PR #11300's base commit (`0ff3c1134`) with `balance_factor = 1.0`. Verify whether `kmeans.rs` changed between `pylance 14.0.3` and `0ff3c1134~1`.

### 2. `spherical=True` vs Euclidean L2 mismatch between `fem` and `lem`
- **Where:** `train.py` L59; `e_means.rs` L18–26, L209.
- **Issue:** `fem`, `oemp`, and `ogpu` train **spherical e-means** (`spherical=True`, projecting centroids to unit length during updates and closing). PR #11300's `lem` only implements **Euclidean L2 e-means** on unit-normalized inputs (centroids shrink inside the sphere to norm ~0.65–0.82).
- **Impact:** Comparing `fem` vs `lem` does not isolate FAISS C++/BLAS vs Lance Rust—they optimize different objectives.
- **Fix:** Add a `fem-l2` arm (`NumpyEmeans(..., spherical=False)`) at `4,096` (and `32,768` if budget allows) for an exact apples-to-apples implementation benchmark against `lem`, and label `fem`/`oemp`/`ogpu` clearly as spherical e-means.

### 3. `evalg.py` reports balance and QE on *unit* centroids, not the *L2* partitions Lance actually indexes
- **Where:** `evalg.py` L59–107; `report.py` L57–73.
- **Issue:** `evalg.py` normalizes every centroid set (`U = unit(C)`) and computes `qe_mean_cos`, `largest_over_mean`, `empty`, and `gini` by inner product against `U`. However, all L2 arms (`lh`, `lhr`, `lflat`, `lhrel`, `lem`) return unnormalized member-mean centroids, and Lance `IVF_PQ` assigns rows by L2 (`part-asis`, minimizing `1 + ||c_j||^2 - 2 <x, c_j>`). Shorter centroids shrink their Voronoi cells under L2, so `part-asis` and `part-unit` produce **different partition sizes, empty counts, and Ginis**.
- **Impact:** `report.py` prints unit-centroid balance columns beside `asis` search recall, misstating the actual index partition balance.
- **Fix:** In `evalg.py`, compute and store `largest_over_mean`, `empty`, `gini`, and L2 QE on **both** `unit` partitions and actual `asis` L2 partitions (and `mean` where computed). Display `asis` balance alongside `asis` recall in `report.py`.

### 4. `float16` switch at `262,144` breaks scaling curves and will upcast/OOM `lem` and `fem`
- **Where:** `train.py` L127–128; `e_means.rs` L223; `faiss/contrib/e_means/e_means.py` L550.
- **Issue:** At `k = 262,144`, `big = len(rows) * dim * 4 > 40 GiB` switches `X` to `float16` (~31.5 GB wiki, ~28.2 GB monet), while `4,096` and `32,768` run in `float32`:
  - `lh`, `lhr`, `lflat` run native `Float16Type` Rust kernels (2× lower memory bandwidth).
  - `lem` immediately runs `arrow::compute::cast(data.values(), &DataType::Float32)?` **inside the timed call**, allocating ~63 GB FP32 + ~3.2 GB `f64` sums on top of the 31.5 GB `Float16Array` (~98 GB in the Rust child alone, plus Python's copy while piping).
  - `fem` immediately runs `x = np.ascontiguousarray(x, dtype="float32")` **inside the timed call**, allocating ~63 GB FP32 on top of the 31.5 GB input (~95 GB).
  - `oemp` / `ogpu` upcast per chunk/cell.
- **Impact:** Mid-curve dtype discontinuity gives `lh`/`lhr` an artificial 2× bandwidth boost at `262k` while penalizing/OOMing `lem` and `fem`.
- **Fix:**
  - Do **not** run flat CPU arms (`fem`, `lem`, `lflat`) at `262,144` (see #5 below).
  - Add a `65,536` (`65k`) point (`256 * 65,536 = 16.8M` rows, fits in `float32` on **both** Wikipedia and MONET at full 256 rows/centroid) if you want a clean equal-dtype, equal-density scaling curve.
  - Explicitly label `262,144` as the **`float16` + whole-corpus** regime (comparing `lh`, `lhr`, `oemp`, `ogpu`).

### 5. Flat CPU arms (`fem`, `lem`, `lflat`) will blow the 150 CPU-core-hour budget at `32k` / `262k`
- **Where:** Live `timing.jsonl` (`wiki`, `4,096` centroids).
- **Observed at `4,096`:** `lh` = 1.10 s (13 core-s); `oemp` = 10.18 s (109 core-s); `fem` = 43.2 s (392 core-s).
- **Scaling:** Flat exact assignment scales as $O(n \cdot k \cdot d)$:
  - `4,096 -> 32,768` is **64×** more work → `fem` ≈ **45 min (~8–9 core-h) per run** (~25 core-h for 3 seeds on Wikipedia; ~50 core-h on 768-d MONET). `lem` and `lflat` will be comparable or slower.
  - `32,768 -> 262,144` is another **~40×** on Wikipedia → **~30 hours (~300+ core-h) for a single run**, exceeding the entire 150 core-h ceiling on one seed.
- **Fix:**
  - Cap `lflat` at `4,096` (or 1 seed at `32,768` only if wall time is bounded).
  - Run `fem` and `lem` at `32,768` for **1 seed** (or fewer epochs first to measure per-epoch time before committing to 5 epochs), and **skip flat CPU arms at `262,144`**.
  - Reserve `262,144` for hierarchical/GPU arms: `lh`, `lhr`, `oemp`, `ogpu`.

---

## P1 — Evaluation & Methodology Flaws

### 6. `idx.py`: `limit(100).refine_factor(20)` inflates `recall@10` and masks PQ differences
- **Where:** `idx.py` L16, L67, L81–91.
- **Issues:**
  1. `ds.search(q).limit(100).nprobes(np).refine_factor(20)` exact-reranks **`100 * 20 = 2,000` candidates** (not `10 * 20 = 200`), then takes the top 10 of those 2,000 for `recall10`. This largely erases PQ residual quality differences between centroid sets.
  2. `create_index` refits a fresh PQ codebook on every run, introducing unmeasured PQ training variance across arms.
  3. `NQS = 500` on 1 seed has ~0.4–0.6 pp SE on `recall10`, and per-query recall arrays are discarded (`st.mean(r10)` only), preventing paired bootstrap CIs.
  4. Only `GRID[2]` (`nprobes=16`) is warmed up, and only `latency_ms_mean` is saved.
- **Fix:**
  - Run `limit(10).refine_factor(20)` (true top-10 refined recall) and `limit(10)` without refine (`refine_factor=None` raw PQ recall) separately from `limit(100)`.
  - Compute **pure IVF bucket recall** (fraction of true top-10 contained in the `nprobes` nearest partitions) directly from the exact partition files already saved by `evalg.py` — cheap, zero PQ variance, cleanly separates partition geometry from PQ residuals.
  - Bump to **2,000–4,096 queries** (reuse the G12 dev queries already on disk) and save per-query recall arrays so paired CIs can be computed.
  - Warm up each `nprobes` or record `latency_ms_p50` / `latency_ms_p95` alongside mean.

### 7. "Matched row visits" is invalid across hierarchical vs flat trainers
- **Where:** Plan L28; `queues/q2-4096-lance.txt`; `evalg.py` L52.
- **Issue:** In 16-way hierarchical k-means (`lh`), each row visit compares a vector against **16 centroids**. In flat e-means (`lem`, `fem`), one row visit compares against **all `k` centroids** (`4k–262k`, i.e., 250× to 16,000× more FLOPs per visit). Matching row visits equalizes neither FLOPs nor wall time. In addition, `q2-4096-lance.txt` only sweeps `fem`/`oemp` (not `lem`), and `evalg.py` L52 (`if '-e' not in t['tag']`) skips downstream search evaluation for all `-e` runs.
- **Fix:** Replace "matched row visits" with a **Quality vs. Wall-Time Pareto sweep**:
  - `oemp` and `lem`/`fem`: `epochs ∈ {1, 2, 3, 5}` (where feasible).
  - `lhr`: `refine_iters ∈ {0, 1, 2, 5}`.
  - Evaluate QE on all sweep points, and search recall on the frontier points.

### 8. Sample density saturates at `262,144`
- **Where:** `ct.py` L115; Plan L27.
- **Issue:** `256 * 262,144 = 67.1M` exceeds both datasets: Wikipedia drops to **156 rows/centroid** and MONET drops to **70 rows/centroid** (3.6× sparser than `4k`/`32k` and LanceDB's 256/centroid benchmark).
- **Fix:** Add `65,536` (`65k`, `16.8M` rows = 256/centroid on both corpora) for clean scaling, and clearly separate `262,144` as a low-density / whole-corpus test.

### 9. `maps.py`: Flat `I1` + single UMAP seed misses the real map recipe and risks layout noise
- **Where:** `maps.py` L52, L103–123; Plan L37.
- **Issue:**
  1. Only evaluates flat `I1` (rows placed among 15 nearest `32k` centroids, no fine level). G12 showed `I1` is not a passing map (`79/78` vs `96/86` ref on Wikipedia); the passing recipe is `N1x`. `I1` exaggerates near-range sensitivity to `32k` QE while failing to measure whether a better `32k` trainer reduces `N1x` seam loss or improves Leiden containers.
  2. Single cuML UMAP seed (`random_state=0`) on 1 trainer seed has ~0.5–1 pt layout variance.
- **Fix:**
  - Run **3 UMAP seeds** (`0, 1, 2`) per `32k` centroid set (takes < 1 min on GPU) and report mean + spread.
  - Run at least **one paired `N1x` comparison** (best hierarchical k-means `lhr` vs best e-means `oemp`/`ogpu` on Wikipedia and MONET) to verify whether top-level trainer choice moves the actual passing recipe.

### 10. Frame `O-emp` and `M128` accurately in the report
- **`O-emp` is 2-level, not a 16-way tree:** `train.py` L71–92 fits $\sqrt{k}$ coarse cells on `2048 * sqrt(k)` rows (only 2.5% of Wikipedia at `262k`), assigns the whole sample exactly via `IndexFlatIP`, then runs fine e-means per cell. PR #11300 (`lem`) is **flat** e-means. Neither is a 16-way hierarchical e-means like LanceDB's blog post—state this explicitly when comparing against the post's speedups.
- **`M128` PCA truncation confounder:** Top-128 PCA components of 768-d MONET (`ct.py` L91–96) have lower intrinsic dimensionality and higher SNR than a real 128-d embedding, which can let `lh`/`lhr` early-stop (`tol=1e-4`) in fewer iterations while e-means always runs fixed epochs. Log k-means iteration counts to convergence, and reconcile plan L25 ("timing-only") vs `ct.py` L30 ("timing and quantization only").

---

## P2 — Harness & Timing Bugs (Already Visible in Live Logs)

### 11. `timed.py`: Sub-0.5s invalidation bug, `TRAIN_START` pipe race, and `load1` self-throttling
- **Where:** `timed.py` L31–34, L88–107; `train.py` L46–48; live `timing.jsonl` and `timed-q2.log`.
- **Bugs observed:**
  1. **Sub-0.5s invalidation:** `timed.py` samples `/proc` every `0.5 s` and requires `len(W) > 0` (`samples_in_window > 0`) inside `[TRAIN_START, TRAIN_END]`. Any run faster than `0.5 s` (e.g., `lh` on `m128` at `4,096`, or `ogpu` at `4,096`) will fail validation, rename its centroids `.invalid`, and waste 3 retries.
  2. **`TRAIN_START` pipe race:** `train.py` prints `TRAIN_START` *after* `p.stdin.close()`, by which time `lance_harness` has already begun training. In `timed-q2.log`, `lh` wiki `4k` (`1.10 s`) already recorded `busy_threads_median: 2` across only 3 samples because of this race.
  3. **`load1` self-throttling:** Waiting for 1-minute system `load1 <= 4.0` causes every 12-thread run (`fem` pushes `load1` to `7.1`) to stall the *next* run in your own queue for 75–345 seconds (`waited_for_quiet_s: 345` on `fem` seed 2), while still allowing `lhrel` seed 2 to fail (`valid: false`, `others_cores_60s_max: 8.18`) when another job spiked immediately after launch.
- **Fix:**
  - Poll `/proc` every `0.1 s` (or waive `len(W) > 0` when `train_wall_s < 0.5` if pre/post `others_cores` is quiet).
  - Have `lance_harness` print a `TRAIN_START` marker right before `train_kmeans` (or trust `lance_harness`'s internal `Instant::now()` / `/proc/self/stat` timing and widen `W` slightly for background-load checking).
  - Gate quiet-wait on **instantaneous `others_cores`** (system CPU minus your own process tree over a 2–5 s sample) instead of 1-minute `load1`.

---

## Summary Action Checklist for the Executing Agent

1. **Before `32k`:** Patch `timed.py` (0.1 s polling + `others_cores` quiet gate), `evalg.py` (log both `unit` and `asis` balance/QE), `idx.py` (separate `limit(10).refine_factor(20)`, raw PQ `refine_factor=None`, pure IVF bucket recall, 2k–4k queries, save per-query recalls), and `maps.py` (3 UMAP seeds).
2. **Add controls:** Add `lh-b0` (`--balance 0`) and `fem-l2` (`spherical=False`) at `4k` / `32k`.
3. **Replace matched row visits** with Pareto sweeps (`epochs ∈ {1, 2, 3, 5}` for `oemp`/`lem`/`fem`, `refine_iters ∈ {0, 1, 2, 5}` for `lhr`).
4. **Budget & memory guardrails:** Cap flat CPU arms (`fem`, `lem`) at `32k` (1 seed) and `lflat` at `4k`; **do not launch `fem`/`lem`/`lflat` at `262k`** (OOM + >300 core-h). Consider adding `65,536` (`65k`, `float32`, 256 rows/centroid on both corpora) for clean scaling, and label `262,144` explicitly as `float16` + whole-corpus.
5. **Map reality check:** Add at least one paired `N1x` map test (`lhr` vs `oemp`/`ogpu`) at `32k` so conclusions apply to the actual passing map recipe, not just `I1`.
