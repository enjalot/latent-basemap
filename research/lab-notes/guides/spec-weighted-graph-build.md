# Agent spec: weighted (fuzzy) neighbor graphs at 30M–405M, locally

**Status:** open engineering task, 2026-07-20. This is deliberately OUTSIDE the
basemap-100m round protocol: inputs, outputs, and validation are fully
specified below, there is no hypothesis to test, and nothing here trains a
map. You build a tool and artifacts; the research side then pre-registers a
round that consumes them. Do not create round/result/review files, do not
touch `~/code/latent-basemap-run` (the release checkout), and do not start
GPU work while a research queue holds the GPU (see Constraints).

## The problem in one paragraph

The basemap trainer's single best known quality lever is **weighted edge
sampling**: drawing neighbor-graph edges in proportion to UMAP's fuzzy
membership weights instead of uniformly (+0.068 ffr at 3 seeds, and it
reduces the map's over-separation). But the only weighted graphs we can
build today come from in-RAM `umap-learn` calls that top out around 2–4M
rows, while the graphs at ship scale — `edges_30m_k15.npz` and
`edges_150m_k15.npz` — carry **constant weights** (they were built on Modal
with FAISS IVF_PQ topology and uniform 1/k weights; Modal is wound down).
Every 30M+ map is therefore trained with the weaker uniform recipe. Your job:
produce real fuzzy weights for the 30M graph (required), the 150M graph
(required), and a path to 405M (design + measured feasibility, build
optional), on this one machine.

## Hardware and environment

- One RTX 5090 (32 GB VRAM), 123 GB RAM (~106 GB usable, **swap exhausted —
  an overshoot OOM-kills, it does not swap**), fast NVMe at `/data`
  (~3 TB free).
- Work in `~/code/latent-basemap` (dev repo; add new files, don't refactor
  trainer/scorer code). Python via `uv run` in that repo; torch 2.11 cu128.
  `faiss` in this venv is **1.13.2 CPU-only** (`faiss.get_num_gpus() == 0`).
- A RAPIDS/cuML env exists at `/data/latent-basemap/cuml-env` (launcher
  `cuml_py`) if you want cuVS/GPU-kNN; see the gotchas note in
  `latent-labs` memory/logs before pip-installing anything there.
- Memory discipline: never materialize a ≥2 GB array you could stream
  (`np.load(..., mmap_mode='r')`, chunked gathers).

## Inputs on disk (verified 2026-07-20)

| thing | path | shape/schema |
| --- | --- | --- |
| 30M embeddings (the exact rows the 30M graph indexes) | `/data/latent-basemap/runs/round-0010/materialized/chunk-000{00..29}/embeddings.npy` | 30 × (1,000,000 × 384) fp16, row order = graph node ids |
| 405M embeddings (three corpora) | `/data/embeddings/{fineweb-edu-sample-10BT,RedPajama-Data-V2-sample-10B,pile-uncopyrighted}-chunked-120-all-MiniLM-L6-v2/train/data-*.npy` | fp32/fp16 shards, ~405.5M rows total |
| 30M uniform graph (topology to upgrade) | `/data/checkpoints/pumap/edges_30m_k15.npz` | `sources` int32 (450,000,000), `targets` int32, `weights` float32 (constant), `n_nodes`, `k=15`, `nprobe` |
| 150M uniform graph | `/data/checkpoints/pumap/edges_150m_k15.npz` | same schema, 2,250,000,000 directed edges (7.4 GB npz) |
| FAISS indices used to build those topologies | `/data/checkpoints/pumap/faiss_ivf_pq_{30m,150m,15m,3m,1000000}.index` | IVF_PQ; CPU-searchable with the venv's faiss |
| Reference fuzzy builder (ground truth ≤~4M) | `/data/latent-basemap/build_fuzzy_edges.py` | `umap.umap_.fuzzy_simplicial_set(X, n_neighbors, metric='cosine')` → same npz schema |
| Reference fuzzy artifact (format example) | `/data/latent-basemap/jina-en-2M-nested/edges_k50_fuzzy.npz` | k=50 fuzzy, weight med ≈ 0.075 |
| Existing sigma/rho/membership code | `~/code/latent-basemap/basemap/pumap/parametric_umap/utils/graph.py` — `compute_sigma_i_faiss` (:420, whole-X-in-RAM, the thing that doesn't scale), `compute_p_umap` (:287, rho/sigma → membership + symmetrization) | |
| The consumer (defines the contract) | `~/code/latent-basemap/basemap/pumap/parametric_umap/datasets/edge_list_dataset.py` — `load_edge_arrays` (:29) mmap-loads the npz; `weighted_edge_sampling=True` (:161-230) validates finite/non-negative/positive-total weights, builds a float64 CDF, warns "constant weights → uniform-equivalent" | |
| Hashing helpers for manifests | `~/code/latent-basemap-run/basemap/artifact_identity.py` (`sha256_file`, `ordered_array_sha256`, `canonical_json`) — copy or import read-only | |
| Old sharding sketch | `~/code/latent-basemap/docs/SCALE_OPTIMIZATION_PLAN.md` § "Step 5: Sharded k-NN for 100M+ Scale" (never implemented) | |

Background reading (why this matters, what numbers hang on it):
`latent-labs/guides/basemap-universal-projector-review-2026-07-19.md`
(gap #2), `latent-labs/logs/process/2026-07-06_2m-cliff-diagnosis-uniform-weights.md`
(the uniform-weights bug story), `2026-07-07_fidelity-scaling-law.md`
(what fuzzy weights bought at each scale).

## The math you must reproduce (UMAP fuzzy simplicial set)

For each node *i* with its k nearest neighbors and cosine distances
`d_ij` (ascending):

1. `rho_i = d_i,1` (distance to the nearest neighbor; more precisely the
   smallest positive distance).
2. `sigma_i` solves `sum_j exp(-max(0, d_ij - rho_i) / sigma_i) = log2(k)`
   by binary search (umap-learn: 64 iterations, `SMOOTH_K_TOLERANCE=1e-5`,
   `MIN_K_DIST_SCALE` floor of 1e-3 × mean distance — match umap-learn's
   `smooth_knn_dist` exactly, including its edge cases; read the umap-learn
   source rather than guessing).
3. Directed membership `w_ij = exp(-max(0, d_ij - rho_i) / sigma_i)`.
4. Symmetrize with the probabilistic t-conorm:
   `W = W + Wᵀ − W ∘ Wᵀ` (elementwise), i.e. for a pair (i,j):
   `w = w_ij + w_ji − w_ij·w_ji`, where a missing reverse edge contributes 0.
   umap-learn's `set_op_mix_ratio=1.0` default. Note the symmetrized graph
   has edges in BOTH directions with the SAME weight (the existing 2M fuzzy
   artifact and the trainer both use directed edge lists; keep both
   directions, mirroring what `fuzzy_simplicial_set(...).tocoo()` emits).

Your correctness oracle is `umap-learn` itself (0.5.12 in the repo venv,
verified 2026-07-20; it is what `build_fuzzy_edges.py` imports). Anywhere your fast path
disagrees with `fuzzy_simplicial_set` beyond tolerance on identical inputs,
your fast path is wrong.

## Two build paths — do A, then decide on B with data

**Path A (required): weights on the existing topology.** The 30M/150M npz
files already contain the neighbor lists (IVF_PQ approximate kNN; the
`nprobe` used is recorded in the file). Distances were NOT stored, but
recomputing them is cheap: stream the directed edge list in chunks, gather
both endpoint vectors from the fp16 shards (mmap or GPU-resident X for the
30M case — 23 GB fits in VRAM), compute exact cosine distances on GPU, then
run steps 1–4. Spot-checked 2026-07-20: the 30M file's weights are the
constant 1/15 = 0.0667, `nprobe=64`, and the first 5M edges are
source-sorted ascending (verify global sortedness yourself before relying
on it). The nontrivial parts are (a) grouping directed edges by source to
get each node's neighbor-distance list, and (b) the symmetrization join at
2.25B edges: pairing (i→j) with (j→i) needs a sort or partitioned hash join
that respects the RAM budget (450M edges × 12 B ≈ 5.4 GB is easy in RAM;
2.25B × 12 B ≈ 27 GB is still in RAM but leave headroom — an external
merge or per-partition join over `/data` is the safe design).
Caveat to quantify, not hand-wave: rho/sigma calibrated on IVF_PQ-approximate
neighbor sets differ from exact-kNN calibration. Measure it (V2 below).

**Path B (design required, build optional): fresh exact-ish topology.**
Brute-force exact kNN at 30M×30M is ~10^17 FLOPs — not happening on one
card in reasonable time. If Path A's topology proves too lossy (V2 recall
against exact kNN on a sample < ~0.9, or weight agreement poor), the options
to evaluate are: GPU IVF (faiss-gpu or cuVS) rebuilt at higher nprobe,
cuVS CAGRA (graph-based ANN, strong on GPUs, but 30M×384 fp16 + graph must
fit in 32 GB — check), or a two-pass IVF with exact re-rank of the top-64
candidates. Deliver a one-page decision memo with measured recall/throughput
numbers on the 3M rung (index exists) even if you don't build B.

## Deliverables

1. **Tool**: `experiments/build_weighted_graph.py` (new file(s) in
   `~/code/latent-basemap`; a package under `basemap/tools/` is fine too) —
   CLI that takes an edge npz + embedding shards → weighted npz. Streamed,
   resumable (chunk done-markers), deterministic, with `--validate` modes
   for the battery below. Plus focused tests (small synthetic + 100k real).
2. **Artifacts** (schema identical to the inputs so the trainer needs zero
   changes — same keys, real `weights`, plus your build provenance):
   - `/data/checkpoints/pumap/edges_30m_k15_fuzzy.npz`
   - `/data/checkpoints/pumap/edges_150m_k15_fuzzy.npz` (sharded
     `edges_150m_k15_fuzzy/part-*.npz` + a tiny index JSON is acceptable if
     a single 27 GB npz is unwieldy — but then also ship the trivial loader
     glue and prove `load_edge_arrays` compatibility, or concatenate)
   - `<artifact>.manifest.json` per artifact: input hashes (edge npz,
     shard list), parameters (k, metric, nprobe inherited, tolerance),
     `sha256` of each output array (`ordered_array_sha256`), weight
     summary stats, wall/RAM/VRAM peaks, code commit.
3. **Validation report**: `docs/WEIGHTED_GRAPH_VALIDATION.md` in the repo
   with the V1–V4 results (below), honest about every deviation.
4. **Feasibility memo** for 405M (in the same report): measured throughput
   extrapolation, RAM/disk budget, and the Path-B decision memo.

## Validation battery (all must be in the report)

- **V1 — exactness at 100k.** Take a 100k-row slice of the 30M pack. Build
  exact kNN (brute force GPU, k=15, cosine), run YOUR rho/sigma/membership/
  symmetrization, and compare against `fuzzy_simplicial_set` on the same
  slice: edge-set equality on the exact topology, and weight max-abs-diff
  ≤ 1e-4 (fp32). This validates the math in isolation.
- **V2 — topology honesty at 3M.** Using `faiss_ivf_pq_3m.index` +
  the recorded nprobe, measure recall@15 of the IVF_PQ neighbor lists
  against exact GPU kNN on ≥50k sampled nodes. Then compare fuzzy weights
  built on approximate vs exact topology (distribution + per-shared-edge
  agreement). This is the number that decides whether Path A's 30M/150M
  artifacts are trustworthy and whether Path B is needed.
- **V3 — consumer contract at 30M.** Instantiate the trainer's edge dataset
  with `weighted_edge_sampling=True` on your 30M artifact: CDF builds, no
  "constant weights" warning, no validation errors; draw ≥10M samples and
  show the empirical edge-draw distribution matches the weights; record RAM
  and load time. Weight stats should be sane vs the 2M reference (median
  well below 1; if your median is ~1.0 something is wrong).
- **V4 — spot physical check.** For 20 random nodes at 30M, print their
  neighbor rows' texts... you don't have texts; instead verify numerically:
  the highest-weight neighbor of a node is (almost always) its smallest-
  distance neighbor, weights decay with distance within each node, and
  symmetrized weights for mutual pairs exceed either directed membership.

No claims beyond the battery: this work does NOT show weighted training
helps at 30M (that is the research side's A/B; your artifacts make it
possible).

## Constraints

- **GPU courtesy:** research rounds own the GPU when running. Before any
  GPU stage: `nvidia-smi` must show no compute process, and check
  `http://gsv.local:8710/` (roundwatch) for a live activity. Your GPU
  stages should checkpoint at least every ~10 minutes so you can yield and
  resume. CPU/IO stages can always run.
- Disk: keep everything under `/data`; new artifacts ≤ ~80 GB total; don't
  delete or overwrite the uniform graphs (they are pinned inputs of issued
  rounds).
- Never modify `~/code/latent-basemap-run`, `basemap-100m/` round files, or
  the trainer/sampler code. New files + tests only in `latent-basemap`
  (branch off `map-inspection` or `origin/main`, NOT local `main` — local
  main has a known divergence).
- Log a dated entry to `~/code/latent-labs/logs/topics/infra.md` (format per
  `logs/README.md`) when done, with `gsv:`-prefixed artifact paths and the
  headline validation numbers. Do not push `latent-basemap` main.

## Definition of done

`edges_30m_k15_fuzzy.npz` and the 150M artifact exist with manifests; V1–V4
pass and are written up; the 405M/Path-B memo has measured numbers; the
trainer loads the 30M artifact in weighted mode untouched. At that point the
research queue can register the weighted-vs-uniform A/B at 30M that the
whole program has been waiting on.
