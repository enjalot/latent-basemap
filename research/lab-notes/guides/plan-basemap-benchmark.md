# Basemap benchmark: baselines at 512K / 2M / 4M across datasets

**Opened:** October 19, 2026 (owner request). **Status, October 22:** the common-recipe 2M development baseline is frozen across all eight conditions and 24 cells. OpenAlex's corrected 512K 2D, 2M 2D, 2M 3D and 4M 2D fits all passed public score and geometry review. Dimension, training-size, matched-density and corrected growth/stability comparisons are complete. On fixed-1M development, B250 is 28.31% for 2M 2D, 33.32% for 2M 3D and 30.24% for 4M 2D; the latter two cost 86.88 and 174.77 full GPU-job minutes. These are one-condition, single-seed results; 4M has the higher B2000 mean. The three-condition ranking intervention failed its registered gates, so conditional zoom quality training was not triggered. The campaign audit passed; broader 3D/4M expansion and historical UMAP 3D score repair remain future work. Original plan retained below; the [current campaign log](../logs/process/2026-10-21_ranking-zoom-campaign.md) records evidence and measured costs.

**Recipe correction:** Historical OpenAlex neural cells used a separate native
recipe and do not support common-recipe comparisons, even when their training
IDs match. All eight conditions now use the same ParametricUMAP champion
implementation, seed 42, optimizer/sampling rules and edge-count training-dose
law. Input width, output dimension and support-derived quantities vary as
declared by the common recipe; dataset identity does not select a different
trainer or shorter schedule. Future templates and artifact binding enforce
this contract. Historical native results and exposed test results remain
separately labeled; the October 21 correction opens no new sealed test.
**Execution update — October 20, 20:09 UTC:** Owner-authorized continuation is active: finish 2M 2D first, then 2M 3D, reusing the 12 completed 2M cells. Cleanup reclaimed 17.18 GiB. Prior campaign closed with 24 completed pilots and 369 accepted panels; its exact snapshots are retained. No 4M expansion is part of this continuation. See the [execution log](../logs/process/2026-10-19_basemap-benchmark-execution.md) and [results](http://gsv.local:5194/explorations-benchmark).
**Scope:** evaluation only. Build one consistent, holdout-disciplined benchmark for latent-basemap across embedding spaces, plus two baselines on it: our neural map and UMAP 0.6dev. New research ideas (hierarchy, zoom, placement) come later and are scored on this benchmark.
**Why now:** recent campaigns compared recipes at mismatched sizes (a 262K hierarchy against a 2M/4M OpenAlex recipe), used dataset-specific panels and treated OpenAlex as the only target. The goal is a better global latent-basemap, and OpenAlex is one large test case among several.

## 1. Rules

1. **Size ladder (training rows):** 512K pilot (exactly 524,288 rows), 2M and 4M evaluation sizes. **2M is the minimum size for any comparative claim**; 512K is only for pilots and debugging. 512K ⊂ 2M ⊂ 4M are nested prefixes of one seeded uniform ordering per dataset.
2. **Same treatment for every dataset:** the same sizes, roles, metrics and baselines. A dataset that can't reach a size is reported as missing, never substituted.
3. **Roles fixed before any fit, disjoint by document family** (URL, article, OpenAlex work family, MONET SSCD duplicate cluster) and by exact-vector digest:
   - `train-{512K,2M,4M}`: nested.
   - `dev-queries`: 4,096 held-out queries, used for development.
   - `test-queries`: 4,096 held-out queries, **sealed**; opened once per frozen recipe.
   - `ref-train`: the training rows themselves (reception: how well held-out points land among the map's own points).
   - `ref-heldout`: a fixed 1M-row held-out reference set, disjoint from every training size. It is the truth population for "how well do unseen points land among other unseen points".
   - `proj-{1M,4M,8M}`: nested held-out projection sets at **2× each training size** (512K → 1M, 2M → 4M, 4M → 8M), disjoint from training, queries and `ref-heldout`. Every method projects them. Exact truth for the dev/test queries is computed against `train ∪ proj` at each size (GPU brute force, 4,096 queries × ≤ 12M rows), which gives recall at 3× training density.
   - `proj-full` (optional, cost only): the full corpus, for throughput, storage and the visual map. No quality claim is made without exact truth.
4. **Exact truth only:** exact top-15 neighbors in the embedding space (FP32, the dataset's metric) for each query against each reference set, with fractional ties. Graph-weight shortcuts are not truth.
5. **Persist everything:** coordinates for training rows, queries and dense references, plus model/state, graph identity and timing, so rescoring never needs a refit.
6. **Existing sealed roles stay sealed:** the OpenAlex final 5K and confirmation sets, the MONET protected families and the prior hierarchy queries are excluded from the new roles and never opened.

## 2. Baselines (methods)

| id | method | how points are projected | notes |
| --- | --- | --- | --- |
| N2 / N3 | neural map, current champion recipe (2D / 3D) | forward pass | reuse existing heads where the training set matches the new roles; otherwise retrain with the recipe at each size |
| U2-d / U3-d | UMAP 0.6dev, defaults (n_neighbors 15 + self, cosine) | frozen-reference insertion | transductive on train rows |
| U2-n60 | UMAP 0.6dev, `negative_sample_rate=60` | same | the window study's best UMAP setting (October 17) |

Prior signal: Card093 (Sept 14) found UMAP 0.6dev beat the neural map at B250 on MiniLM-2M fitted rows (24.2% vs 16.1%), while the neural map won a multiscale AUC. The benchmark repeats that question on held-out queries across datasets and sizes.

### Reusing existing neighbor graphs with UMAP 0.6dev: yes, with two adapters

UMAP 0.6dev's `precomputed_knn=(indices, dists)` takes our graphs. Our graphs are k=15 and **exclude self**, while UMAP expects each row's own index in column 0 with distance 0.
- **Adapter 1:** prepend self, giving k=16, and fit with `n_neighbors=16`. That is the same 15 true neighbors the neural maps trained on.
- **Adapter 2:** supply distances where a graph has none. The OpenAlex 500K/2M/4M graphs store indices only (12M also stores cosine), so recompute cosine distance for the 15 edges (cheap). card033 stores squared Euclidean on unit vectors; convert with d_cos = sqdist / 2.
- **Projection:** with no NNDescent index, UMAP's own `transform` is unavailable. Use the hierarchy campaign's qualified frozen-reference insertion (exact or cuVS query kNN against the training rows), single-threaded per worker. It already has replay checks.

Expected cost: the August MiniLM-2M upstream fit took 159 s on CPU including its own kNN, so precomputed-graph fits at 2M/4M take minutes. Insertion of a 1M dense reference set is the larger cost; the hierarchy campaign measured 19.8 min for 2M points on 4 threads.

## 3. Metrics (one scorer for all methods)

- **B15 / B250 / B2000:** share of each query's exact top-15 recovered among its 15/250/2000 nearest map points. Reported on `ref-train`, `ref-heldout` and `train ∪ proj` (3× training density).
- **Scaled budgets:** B at fixed fractions of the reference count (0.01%, 0.1%, 1%), so sizes can be compared.
- **Ratio to UMAP at the same size:** neural recall ÷ UMAP 0.6dev recall on the same graph, size and panel. This is the "are we using the data" curve across 512K → 2M → 4M.
- **Fitted vs unseen gap:** recall of training rows against recall of held-out queries.
- **Cohorts:** per source, register, field or language, with the worst eligible cohort reported.
- **Stability across sizes:** Procrustes-aligned movement of shared rows between the 2M and 4M maps, plus the spearman of pairwise distances.
- **Cost:** fit wall time, projection throughput, peak RAM/VRAM and bytes stored.

## 4. Datasets and inventory (as of October 19)

Graphs listed are k=15, self-excluded, with their stored distance type. "Head" means an existing trained neural map.

**Owner decision (Oct 19):** benchmark the seven datasets that can reach 4M + 8M projection (MONET DINO in two variants). Jina-Pile and the Qwen/Jina paired FineWeb set are dropped, since their pools are too small.

| dataset | dims / dtype | pool | 512K | 2M | 4M | existing heads | existing holdouts |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| **OpenAlex DenseOn** | 768 fp16 | 125.1M (24.26M local pool) | 500K graph (not 512K), indices only | ✅ graph (cuVS, ≥0.95 recall gate), indices only | ✅ same | 2D+3D at 500K/2M/4M/12M (`training/uniform-*/native-*`) | 250K/5K validation panel, 2M dense refs, sealed final 5K, fresh 5K confirmation, transfer 262K/2048 |
| **MONET CLIP-512** | 512 fp32 | 103.8M | ❌ | ✅ `sandbox/monet-random-clip-2m` (indices+dists) | ✅ `monet-random-clip-4m` | 2D at 2M/4M, 3D via sscd-4m | 4M draw val/test 200K each, `eval-common-v2`, protected families, transfer panels |
| **MONET DINO-1536 (full)** | 1536 fp16 | 103.8M | ❌ | ✅ `substrates/card018-scale2m` (exact) | ✅ `substrates/card033-scale4m` (exact, sqdist) | full-dim 2M/4M heads unverified | transfer panels |
| **MONET DINO PCA-768** | 768 fp16 (6M-fit PCA, renormed) | 103.8M | ❌ | ❌ (6M/12M graphs only) | ❌ | 6M/12M PCA-768 heads (2D+3D) | 6M/12M draw val/test 200K |
| **Jina v5, prompted EN+20-language mix** | 768 fp16 | **30M** (`embeddings/jina30m-multilingual-v1`: 15M EN + 20×750K languages, `Document:` prompt; complete) | ❌ | prior: `jina-ladder-2m-s0` (from the older 6.25M substrate) | prior: `jina-4m-head` (nested in 6.25M) | 2D at 2M/4M on the 6.25M substrate | R0037 2M universe (20K queries, raw jina), R0187 nested-ladder eval core |
| **Jina v5, FineWeb-edu EN** | 768 fp16 | 25.96M | ❌ | ❌ | ❌ | none at these sizes | transfer 262K/2048 + 1M wide refs; 60K `-heldout` set |
| **MiniLM mix (FineWeb/RPJ/Pile)** | 384 fp32 | ~405M | ❌ | ✅ `minilm-mix-2m` (exact k15 edges) and `minilm-mixpilot-2m` (+ social registers) | ❌ | 2D at 2M (several), UMAP 0.6dev 2M coords already exist | per-register val/test in `minilm-base-2m/held_out.json` |
| **MiniLM Wikipedia EN** | 384 fp16 | 41.97M | ❌ | ❌ | ❌ | none | transfer 262K/2048 only |
| ~~Jina v5, Pile~~ | 768 fp16 | 3.40M | dropped: pool too small | | | | |
| ~~Qwen3-0.6B / Jina paired FineWeb~~ | 1024 / 768 fp16 | 1.54M | dropped: pool too small | | | | |

The 6.25M Jina multilingual substrate was small only because that is how much was embedded with the prompt at the time. The 30M prompted set has the same model and prompt, so the benchmark draws from it. Its composition is 50% English and 50% multilingual, versus the 6.25M substrate's mix, so the older 2M/4M heads are prior work, not benchmark roles. Every remaining pool covers 4M training + 8M projection + 1M held-out references + queries (≥ 13.01M rows).

Notes:
- **Nesting and identity:** OpenAlex 2M/4M/12M are nested prefixes of one ordering. MONET CLIP 4M ⊃ random-2m, but CLIP draws come from the 20M pool, not the full 103.8M; DINO 6M/12M draw from the full corpus. Jina 4M is nested in the 6.25M prompted substrate.
- **Holdouts don't match the new rules:** existing holdout panels are role-correct for their own studies, but differ in size, exclusion rules and truth instrument. The benchmark needs new common `dev`/`test`/`ref-dense` roles; old roles enter only as exclusions.
- **Graph quality varies:** exact graphs (DINO card018/033, MiniLM-mix 2M) versus approximate cuVS nn_descent (OpenAlex, gate mean recall@15 ≥ 0.95). Record each graph's audited recall in the benchmark manifest.

## 5. What's missing (work list)

**Data and roles (CPU, plus GPU for graphs; small):**
1. **Roles per dataset:** seeded uniform ordering, nested 512K/2M/4M, plus dev/test 4,096 each and a 1M dense reference, with family/digest exclusions. Where existing nested orderings exist (OpenAlex, MONET CLIP, Jina prompted), adopt them as the 2M/4M sets after verifying that the new roles are disjoint, and derive 512K as their prefix. Otherwise draw fresh.
2. **512K graphs everywhere:** about 15 s on GPU each.
3. **2M/4M graphs for Jina-FineWeb, MiniLM-Wikipedia, MiniLM-mix 4M, Jina multilingual (30M draw) and DINO PCA-768.** OpenAlex 4M took 137 s on GPU.
4. **Exact truth** for dev/test queries against `ref-train` at each size and against `ref-dense`.
5. **Jina multilingual roles:** draw fresh from the 30M prompted set.

**Fits:**

6. **UMAP 0.6dev**, U2-d and U2-n60 at 512K/2M/4M, plus U3-d at 2M, for every dataset (CPU, minutes each).
7. **Neural maps:** reuse heads whose training rows equal the new nested sets, and retrain any missing size with the champion recipe (GPU, about 1–3 h each at 2M/4M). 3D heads at 2M at least.
8. **Projection:** dev/test queries, `ref-heldout` and `proj-{1M,4M,8M}` through every method; optionally `proj-full` for cost.

**Scoring and reporting:**

9. One scorer, one manifest per dataset × size × method, one table and figure set, and a living benchmark page.

## 6. Order of work

1. Write the benchmark manifest and role builder; pilot all datasets at 512K end to end (roles → graph → U2-d → neural → scorer).
2. 2M across all datasets: UMAP first (CPU, parallel), neural heads as the GPU frees up.
3. 4M for every dataset that can reach it.
4. Freeze the baseline table; only then evaluate new research ideas against it.

## 7. Decisions

- **October 19 (owner):**
  - Seven datasets; DINO in both full 1536-d and PCA-768.
  - Held-out projection sets at 2× training.
  - 1M held-out references.
  - A Moonshine index page in the basemap series tracks the benchmark as it fills in: `explorations-benchmark` on the :5194 project.
- **Open:** MONET CLIP draws so far come from the 20M pool. Should the benchmark redraw from the full 103.8M, or keep the 20M pool for continuity with the existing 2M/4M heads?
