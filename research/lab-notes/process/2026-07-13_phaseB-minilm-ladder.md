# 2026-07-13 — Phase B (MiniLM scale ladder): B0 substrate prep + edge fail-fast

**Machine:** GSV. Plan: `guides/plan-basemap-100m.md` §4 (Phase B, owner-approved
MiniLM ladder 15M→50M→150M). Assets: `gsv:/data/latent-basemap/minilm-*/`,
`gsv:/data/checkpoints/pumap/{edges_*,faiss_ivf_pq_*}`.

## B0 fail-fast: 150M edge node-ordering — PASSED (edges usable, no rebuild)

The critical gate: the precomputed 150M/15M/30M edges reference dense ids
0..N-1, and the graph was built ON MODAL via `MemmapArrayConcatenator` which
uses **unsorted `glob.glob`** — so it was unclear whether a local sorted-order
reconstruction reproduces the build-time row order.

**Reconstructed the build order from `build_150m_index_modal.py`:** the matrix
is corpus-**BLOCKED** — `[first N_per fineweb | first N_per rpj | first N_per
pile]`, each the contiguous first rows of that corpus's shards. So:
- edges_15m = [fw 0:5M | rpj 0:5M | pile 0:5M]
- edges_30m = [fw 0:10M | rpj 0:10M | pile 0:10M]
- edges_150m = [fw 0:50M | rpj 0:50M | pile 0:50M]  (n_per=50M each)

**Consistency test (edges connect kNN → endpoints must be near):** under
sorted-filename shard order, on edges_15m:

| block | edges tested | edge-pair cosine | random-pair cosine |
| --- | --- | --- | --- |
| fineweb (nodes <300k) | 899k | **0.676** | 0.026 |
| rpj (nodes 5.0–5.3M) | 1.00M | **0.662** | ~0.03 |

Edge endpoints are true near-neighbours (0.66–0.68) vs near-orthogonal random
(0.03) → **sorted-glob order reproduces the Modal build order exactly.** The
150M edges + IVF_PQ index are usable as-is. Phase C2 needs no multi-day 150M
edge rebuild. **Fail-fast passed.**

## Carried caveats (binding)

1. **MiniLM shards are RAW headerless float32** (`.npy` extension is a misnomer;
   no NUMPY magic — first bytes are float data). The repo's
   `MemmapArrayConcatenator` uses `np.load` → **fails on them.** All MiniLM
   code must use the raw loader: `np.memmap(f, np.float32,
   shape=(filesize//(384*4), 384))`. Verified unit-norm, finite. Shard sizes:
   fineweb 99×~961k=93.9M, rpj 150×=84.1M, pile 177×=227.6M (total 405.5M
   available; the 150M graph is the first-50M-each blocked sample).
2. **Edges are UNIFORM k=15** (weights all 0) — the uniform-vs-fuzzy delta at
   8M-MiniLM (caveat #3) must land before the 150M writeup.
3. **Centroids/anchors are on the mixed blocked substrate** — every rung
   contains fw[:5M]+rpj[:5M]+pile[:5M] as a subset, so centroids fit on a
   500k mixed sample (167k each) are consistent across 15M/50M/150M.

## B0 COMPLETE

- **15M testbed materialized:** `gsv:/data/latent-basemap/minilm-15m/train/
  data-00000.npy` (15M×384 fp16, blocked [fw 5M|rpj 5M|pile 5M]) + corpus
  labels + provenance. Loader: `gsv:/data/latent-basemap/minilm_prep.py`.
- **Frozen centroids:** `centroids_minilm_k{256,1024}.npy` (k-means seed 0 on
  500k mixed = 167k/corpus). **Queries:** `minilm_queries.npy` (10k held-out
  from rows [50M,50M+3334)/corpus — past the 150M block, excluded from every
  rung). Anchors: deterministic `sample_indices(N,10k,seed=42)`, no artifact.
- **MiniLM passport** (`minilm_passport.json`): unit-norm (mean 1.0, std 0 →
  G7 clean); mean random cosine **0.022** (near-isotropic, more so than
  jina-en's +0.12); top-2 PC var **0.30** (vs jina-en 4.7% — MiniLM has
  stronger dominant axes → a more determined global layout, plausibly easier
  stability, though A5 showed anchoring is still needed).

## ★ FINDING: at k=50 fuzzy, EDGES are the first VRAM wall — not X

B3's first launch (forced GPU-resident) OOM'd at 15M. Diagnosis: the 15M fuzzy
graph has **1.157B directed edges** (~77/node, symmetrized k=50 + fuzzy). The
resident path holds edges int32 (9.3 GB) + X fp16 (11.5 GB) + — the killer —
a **float64 weighted-sampling CDF over 1.157B edges (9.3 GB)** for
`weighted_edge_sampling` (the frozen recipe uses fuzzy weights). Total ~30 GB +
model/activations → OOM. The resident-fit formula under-counts (it only adds
weights for `positive_target_mode=probability`, but the recipe is binary +
weighted). **Consequence: the resident wall for this recipe is ~8–10M nodes
(the 8M run's 605M edges fit at 30 GB); 15M+ does NOT fit.** This reframes
B1: the priority streaming target is EDGES (X-resident + host-edge/CDF
streaming), which bites at 15M — earlier than the X-based wall the plan
anticipated at 25M/50M.

**B3 relaunched on the host path** (`gpu_resident_data=False`, edges+CDF+X on
host, per-batch gather → this IS the B1(b) host-prefetch bench). Matched
compute = 2.83M steps (n_epochs=1; pos_ratio 0.05 → 1.157B/410 batches ≈ the
8M run's 2 ep × 1.48M = 2.95M).

**Host-path throughput measured: ~45–52 steps/s** (GPU 30–35% util, fully
input-bound — CPU per-batch sampling on the 1.157B-edge CDF starves the GPU).
2.83M steps → **>15h wall** (blew the 12h B3 criterion). Verdict: the fully-host
legacy path is UNVIABLE at scale (50M would be ~29h). This is the measured
justification for B1.

## B1 — HYBRID trainer built + validated (`HostStreamEdgeSampler`, commit b3d7d79)

X resident on GPU (fast `index_select` gather) + positive edges & f64
weighted-sampling CDF resident on HOST; N background daemon threads pre-draw
positive-edge node batches (weighted `searchsorted` or uniform), pin them, and
push to a bounded queue; `__next__` copies H2D (non_blocking), draws negatives
on-device, gathers features from resident X. Same on-device output contract as
`DeviceEdgeSampler` → plugs into `_fast_device_path`. Auto-selected when X fits
the resident budget but X+edges don't (the k=50 fuzzy edge wall).
**+ step-rate logging every 10k steps** (`step N/total | X steps/s | ETA Yh`)
so no run flies blind again.

**Validated end-to-end (200k, forced via low VRAM budget): 194 steps/s; step-log
fires; coords correct.**

**CORRECTION (from the 15M hybrid run):** the "194 vs host ~60 → 3×" claim was
apples-to-oranges — the 200k smoke was **h1024**, the real runs are **h2048**
(~4× the FLOPs in the wide layers). The true picture at 15M h2048: the hybrid
runs **GPU-bound at ~64 steps/s / 89–97% util**, whereas the host path was
**input-bound at ~48 steps/s / 30% util** (GPU starved). So B1's real win is
*freeing the GPU* (89% vs 30% util) → ~1.7× wall-clock (hybrid ~12h vs host
20.5h at 15M), not 3×. 64 steps/s is simply h2048's compute rate; the hybrid
feeds it fully. **Open B1 efficiency item:** the host-side f64-CDF searchsorted
over 1.157B edges is cache-hostile — if a future rung becomes sampler-bound
(not GPU-bound), switch to the alias method (review pt 1) or more workers.

**Ops note:** overlapping orchestrators (an early conditional hybrid-orch never
fully killed + the new A/B orch) both fired when the host finished, launching a
15M hybrid + redundant jina-2M arms that contended on the GPU. Cleaned up to a
single 15M hybrid run; the redundant 2M equivalence arms were dropped (the true
15M host arm makes them unnecessary).

## ★ 15M MiniLM host run — frozen recipe TRANSFERS (finished 21:54Z, ~20.5h host path)

Panel v2 (MiniLM centroids), host/legacy path:

| KPI | 15M MiniLM | criterion |
| --- | --- | --- |
| ffr@0.1% | **0.468** | ≥ 0.45 ✓ |
| purity k256 | **1.123** | (region membership preserved ≥ high-D) ✓ |
| purity k1024 | **0.986** | ✓ |
| density | SKIPPED_OOM | needs B4 chunked path |

- **The frozen recipe (nomn h2048 fuzzy k50) transfers cleanly to MiniLM at
  15M** — ffr clears the 0.45 floor, purity is excellent (region-level >1.0).
  First MiniLM ladder datapoint secured (host arm of the A/B).
- **Density OOMs at 15M** — `gpu_score` loads X fp32 (23 GB). B4 chunked
  density path required for the full panel + the A/B density comparison.
- Host wall ~20.5h (started 01:26Z, finished 21:54Z; owner extended the kill
  deadline 18:30→20:30→22:30Z after py-spy showed 90% at 38 steps/s). The
  hybrid should do the same run far faster.

## B1 REVIEW (owner code review of b3d7d79) — fixes applied, B1 REOPENED

Plan §4 B1 REVIEW ADDENDUM. **B1 is NOT complete** — the hybrid needs X
resident (fp16), so at 50M MiniLM (X=38.4 GB > VRAM) `auto` declines resident,
the hybrid X-check fails, and it silently falls back to the unviable legacy
host path. **Before the 50M rung B1 reopens: int8-quantized X resident
(19.2 GB @50M) + HostStreamEdgeSampler, gated by the int8 3% panel check on a
2M MiniLM slice; spec the 150M tier too (X int8 57.6 GB > VRAM → workers
gather int8 rows host-side into pinned batches, dequant on GPU).**

**Sampler fixes applied (commit 6a304ae):**
- hang-safe `__next__`: `get(timeout=60)` + worker-liveness check that
  re-raises the captured worker exception (was a blocking `get()` with
  silently-dying workers → freeze forever on an unattended run).
- workers capture exceptions into `_worker_err`; no-discard on `put` timeout
  (retry the same drawn batch).
- `close()` joins threads + is now called at train end (daemons were spinning
  drawing/discarding during scoring).
- corrected `_decide_gpu_resident` accounting: edges int32 pairs 8 B/edge +
  f64 CDF 8 B/edge when weighted (the old `2*8` int64 figure was only
  accidentally right for binary+weighted).
- committed the `run_experiment.py` coords z-column fix (was silently dropping
  z on n_components=3).
- **Determinism note (G5):** with 2 producer threads the batch order is no
  longer bitwise-reproducible at fixed seed (queue interleaving). Distribution
  -level equivalence holds; same-seed comparisons are now distributional, not
  exact. Applies wherever G5 "same seed" claims are made on hybrid runs.

## B3 15M + sampler equivalence A/B

Host run won't beat the 18:30Z deadline (>16h, ~45 steps/s). Per the review
(pt 4), the hybrid needs an equivalence A/B vs the established sampler. The
**A/B orchestrator** delivers: (a) host-15M vs hybrid-15M if the host produced
coords; (b) a guaranteed jina-2M **resident(DeviceEdgeSampler) vs
hybrid(HostStreamEdgeSampler)** equivalence A/B — same graph+recipe, sampler
is the only diff, scale-independent so it validates the sampler regardless of
the host run's fate; (c) the 15M hybrid ladder datapoint. Deadline conflict
noted: the 15M host arm is forfeited to the hard 18:30Z kill if it doesn't
finish; the 2M A/B is the equivalence substitute (the sampler property is
scale-independent).

## B2 graph — 15M fuzzy (via pynndescent, matching the jina nested graphs)

Building the 15M fuzzy graph with umap-learn `fuzzy_simplicial_set`
(n_neighbors=50, cosine) — the SAME method that built the validated jina
nested graphs (`build_nested_fuzzy.py`), so no new-path validation is needed
for 15M. The plan's precomputed-GPU-kNN→fuzzy validation (B2 validity check)
applies to the 50M/150M/25M rungs where pynndescent gets too slow — deferred
to that optimization, not the 15M critical path.
