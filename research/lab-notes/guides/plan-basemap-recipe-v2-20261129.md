# Research & Execution Plan: `latent-basemap` Paper-Quality Validation (`Recipe v2`)

Written 2026-11-29. **Not launched. Starts when the owner launches the unattended executing agent.** Designed to run Stages `S1` through `S6` unattended with pre-registered decision gates (`G-TOP`, `G-PLACE`, `G-SURG`), strict Dev vs. Confirmation separation, and hash-verified table generation.

**Target:** Resolve all methodological, baseline, evaluation, scale-invariance, routing, clumping, and determinism gaps in `gsv:~/code/latent-basemap`, and test whether **`DREAMS` + `umap-learn 0.6`** eliminates the parametric `N6` neural network step altogether.  
**Machine:** `gsv` (RTX 5090 32 GB VRAM, 16c/32t CPU, 123 GB RAM; `401 GiB` free on `/data`, `648 GiB` free on `/data2` when written).  
**Budget:** `20 GPU stage-hours` (forecast `~17.5 GPU-h`), `160 CPU core-hours` (forecast `~142 CPU-h`), `100 GiB` max new scratch under `gsv:/data2/latent-basemap-research/recipe-v2-20261129/` (abort if `/data2` drops below `250 GiB` free).

---

## 0. Non-Negotiable Scientific & Operational Rules

1. **Strict Dev vs. Confirmation Split (Zero Tuning on Confirmation Sets):**
   - **Dev / Calibration Split (used in Stages S2–S3 to choose hyperparameters and ablations):**
     - *Static / Top-Level Dev:* `MiniLM 84.7M` outside dev queries (`2,890` queries, `gsv:/data2/latent-basemap-research/ruler-20261109/j/minilm`), `MONET 69.7M` dev (`j/monet`), `OpenAlex 18.27M` dev (`j/openalex`), and the `4M` dev packs (`minilm4m`, `monet4m`, `openalex4m` under `ruler-20261109/j/`).
     - *Surgery Dev:* **Tier 1 Withheld MONET** (`15.56M` base + `3.77M` arrival = 12 withheld domains + 3 doubled familiar + regular familiar, `gsv:/data2/latent-basemap-research/local-surgery-20261123/t1/`), **8-wave Tier 1 growth replay** (`local-surgery-20261123/growth/`), single arrivals of `bl250k`, `rxrx1`, and `rxrx3` (`local-surgery-20261123/s0/`) onto `t0_monet19m`, plus **`OpenAlex 4M` Dev Withheld-Field Split** (`j/openalex4m`, withholding 2 dev fields + 1 familiar batch to calibrate cone-invariant `fit_all` margin across text and vision).
   - **Confirmation / Test Split (locked behind `FROZEN_RECIPE_V2_SHA256`, run ONCE in Stage S5):**
     - *Static & OOS Test:* `MiniLM 84.7M` sealed `K1` test (`2,900` queries, `ruler-20261109/k/`), `MONET 103.65M` (`4,096` in-map + **`100,000` unseen `newimg-rows.npy`** in `ruler-20261109/n/monet-104m/`), and the 3 fresh spaces (`fineweb-jina` 25.9M, `jina30m` 30M, `wiki-minilm` 42M in `ruler-20261109/l/l2/`, across **3 seeds `0, 1, 2`**).
     - *Vision Surgery Test:* 7-dataset Forward + Reverse sequences (`nct_crc`, `prelinger`, `gz2`, `nih_cxr` holdouts under `local-surgery-20261123/r3/holdouts/`), **unseen R6-breaker collections** (`Places365` 1.80M, `Quick, Draw!` 517.5K, `Met` from read-only `gsv:/data2/hunt-lab/hexmap/{inputs,stores}/`), and a **4-way Mixed Near+Far+Familiar Batch**, across **3 seeds (`0, 1, 2`)** in **2D and 3D**.
     - *Native-Encoder Text Surgery Test:* **OpenAlex 18.25M** (`gsv:/data2/latent-basemap-research/openalex-search-20261122/`, temporal + withheld-field arrivals, 3 seeds) and **MiniLM 42M** (`wiki-minilm` + `gsv:/data/embeddings/` external corpora: `common-corpus-code`, `bluesky-5m`, `common-corpus-danish`, `common-corpus-latin`, `common-corpus-cebuano`, 3 seeds).
2. **Workspace, GPU Lease, & Multi-Agent Isolation:**
   - Create an isolated worktree from `gsv:~/code/latent-basemap` (`main`) at `gsv:~/code/latent-basemap-worktrees/recipe-v2-20261129` on branch `recipe-v2-20261129`. Do not touch `~/code/latent-hunt-lab*` or any served app/world.
   - **Strictly read-only** on `gsv:/data2/hunt-lab/` and all earlier campaign folders under `gsv:/data2/latent-basemap-research/`. Write all new outputs under `gsv:/data2/latent-basemap-research/recipe-v2-20261129/`.
   - Register and maintain your own GPU state file `coordination/gpu-recipe-v2-20261129.json` in `gsv:~/code/latent-labs/coordination/` following `coordination/README.md` (heartbeat $\le 30\text{ min}$, read all `gpu-*.json` before any CUDA launch, 1 GPU job at a time, `26 GiB` process VRAM cap, overlap CPU scoring with independent GPU work where RAM/IO allow). Long jobs run via `systemd-run --user` with `MemoryMax=96G` and a `3x` forecast timeout.
3. **Provenance & Table Hygiene:**
   - Every table in the campaign pages and final report is generated from JSON/NPZ artifacts by `scripts/build_v2_tables.py`, which verifies `recipe_sha256` and `git_commit` and refuses mismatched runs. No hand-typed numbers.
   - Misses go in the top summary. Never call a missed gate or within-seed-noise difference "validated", "robust", or "best".

---

## Stage S1: Metrology Overhaul & Zero-Rebuild Audits (`~1.5 GPU-h`, `~8 CPU-h`)

**Goal:** Fix scale-confounded evaluation (`ntop = n // 1000` truth-window drift) and add missing distortion, clumping, and uncertainty metrics before changing any algorithm.

### S1.1 Upgrade `basemap/recipe/score.py` & Add `basemap/recipe/diagnostics.py`
Retain `wide@k` (`k ∈ {15, 100, 400, 2000, 10000}` against `ntop = max(15, n // 1000)`), `B15`, and `R0.1%` for backward comparability, and add:
1. **Scale-Free Exact Neighborhood Preservation `B@k` ($Q_{NX}(k)$ for $k \in \{15, 100, 400, 2000, 10000\}$):** Fraction of the query's $k$ nearest map neighbors in its exact top-$k$ source neighbors ($K_{\text{truth}} = k$).
2. **Frozen-$T_0$ Base Denominator (`wide_t0@k`, `R01_t0`):** Optional `--truth-n <N0>` so base-map queries scored after `update` evaluate against fixed `ntop = N0 // 1000` (proving `0.00` artificial score drift on unmoved $T_0$ rows when unrelated islands arrive).
3. **Inductive Out-of-Sample Query Mode (`--query-vectors`, `--query-coords`):** Clean evaluation of held-out unseen queries against the map's reference population without self-row aliasing.
4. **Distortion, Global Order, & Clumping Panel (`diagnostics.py`):**
   - **Monte-Carlo Trustworthiness $T(k)$, Continuity $C(k)$, and Rescaled Co-Ranking $R_{NX}(k)$** (`k ∈ {15, 100, 400, 2000}`) on `4,096` queries against a deterministic `100,000`-row reference subsample.
   - **False-Neighbor Source-Distance Excess (`excess15_mean`, `excess15_p95`):** Mean and p95 positive chord-distance excess above each query's exact 15th source neighbor (`research/markdowns/0269-distance-aware-neighbor-quality.md`).
   - **Global Shepard Correlation (`spearman_global`):** Pairwise map Euclidean vs. source chord distance Spearman $\rho$ across `2,048` stratified points (`2.09M` pairs).
   - **Spatial Clumping Panel:** Depth-8 and depth-13 quadtree (2D) / octree (3D) `over64_share` (share of rows in leaf cells with $>64$ points), `cell_entropy_bits`, **Gap Index** (`0208-gap-index.md`), and within-cell radial ratio `median(||y_row - y_c0|| / gap_c0)`.
   - **Paired Bootstrap Uncertainty:** `paired_bootstrap_ci(sc_a, sc_b, n_boot=1000, seed=0)` reporting paired mean deltas and 95% / 99% CIs.

### S1.2 Zero-Rebuild Audits on Existing Flagship Artifacts
1. **103.65M Inductive OOS Audit (`N8` `newimg-rows.npy`):** Score the saved `100,000` unseen MONET images (`ruler-20261109/n/monet-104m/newimg-{rows.npy,100k.npz,src.npz}`) on the 103.65M 3D and 2D maps via both **exact $2^{20}$ placement** and **`pq64-d50` client lookup**, beside the `4,096` in-map queries.
2. **Raw 1,536-d DINOv2 ViT-g Ground-Truth Audit:** Re-score saved R5 and R6 19.33M surgery coordinates against **exact 1,536-d DINOv2 truth** (`local-surgery-20261123/s0/{bl250k,rxrx1,rxrx3}` and `/data2/monet/pool-20m/dino1536.f16.npy`) alongside PCA-768 truth.

---

## Stage S2: Network-Free Top-Level Benchmark — `DREAMS` vs. `umap-learn 0.6` vs. `3D SOM` vs. `N6` (`~1.5 GPU-h`, `~25 CPU-h`)

**Goal:** Determine whether `DREAMS` (`0261-dreams-global-regularization.md`) or `umap-learn 0.6` on the $2^{15} = 32,768$ coarsest centroids matches or beats the 3-hour `N6` neural MLP across all scales (`k = 15..10,000` and `spearman_global`) in `< 120 s`, allowing us to drop neural training completely.

**Critical `umap-learn 0.6` Guard:** In `umap-learn 0.6.x`, `compatibility_layout` defaults to `None`, which emits a `FutureWarning` and silently falls back to legacy `0.5.x` layout! Build a dedicated venv (`recipe-v2-20261129/env/umap06`) with `umap-learn >= 0.6.0`, explicitly pass **`compatibility_layout=False`**, assert `umap.__version__ >= '0.6'`, and log all optimizer/init arguments.

### S2.1 Candidate Top-Layout Arms on $2^{15} = 32,768$ Centroids (`dim ∈ {2, 3}`, Seeds `0, 1, 2`)
Reuse existing disk `levels`, `parents`, and row `top15` via `basemap.recipe init`:
1. **`Ctrl-N6` (3D Neural Baseline):** Saved 650,874-step `ResidualBottleneckMLP` (`~3.1 GPU-h` training cost).
2. **`Ctrl-U05` (0.5.12 Baseline):** `umap-learn 0.5.12`, `metric='cosine', init='spectral', n_neighbors=15, min_dist=0.1`.
3. **`U06-Rec-Adam` (`umap-learn 0.6` Recursive + Adam):** `compatibility_layout=False, init='recursive', optimizer='adam', metric='cosine'`, sweeping `n_neighbors ∈ {15, 30, 50}` and `min_dist ∈ {0.1, 0.3}` on Dev (`MiniLM 84.7M dev`, `MONET 69.7M`, `OpenAlex 18.3M`).
4. **`U06-Rec-Mom` (`umap-learn 0.6` Recursive + Momentum):** Same with `optimizer='momentum'` (plus `init='pca'` control).
5. **`DREAMS-CNE` (2D & 3D GPU Contrastive DREAMS, `basemap/recipe/dreams.py`):**
   - Optimize $Y \in \mathbb{R}^{32768 \times d}$ ($d \in \{2, 3\}$) on the exact 15-NN symmetric graph $G_{15}$ of the $2^{15}$ centroids (`750` epochs, `500` negatives):
     $$\mathcal{L}(Y) = (1 - \lambda)\,\mathcal{L}_{\text{CNE}}(Y; G_{15}) + \frac{\lambda}{N}\,\|Y - \alpha P\|_F^2, \qquad \alpha = \operatorname{stopgrad}\!\left(\frac{\|Y\|_F}{\|P\|_F}\right)$$
     where $P \in \mathbb{R}^{32768 \times d}$ is top-$d$ PCA of the $2^{15}$ centroids. Sweep $\lambda \in \{0.01, 0.03, 0.10, 0.25\}$ and Cauchy vs. UMAP output kernel on Dev.
6. **`DREAMS-openTSNE-2D` (Upstream Parity Check):** Official `openTSNE` + PCA regularizer (`berenslab/dreams-experiments`) in 2D on Dev to verify parity with `DREAMS-CNE`.
7. **`U06-DREAMS` (Hybrid):** `U06-Rec-Adam` warm-started from `DREAMS-CNE` (and light $\lambda \|Y - \alpha P\|_F^2$ post-tether).
8. **`SOM32` (`32×32×32` / `181×181` Batch Cosine SOM + Optional `U06` Relaxation):** Tests `32³` exact lattice, `38³` canyon-carved lattice, and SOM-initialized `U06-Rec-Adam`.

### S2.2 Pre-Registered Gate `G-TOP`
- Screen all arms at centroid levels ($2^{15} \to 2^{18}/2^{20}$) across the 3 Dev spaces (3 seeds), select **at most 2 finalists** (best `U06` and best `DREAMS` / `U06-DREAMS`), then run full row placement and `S1` scoring on Dev (`MiniLM 84.7M dev`, `MONET 69.7M`, `OpenAlex 18.3M`) and Confirmation (`MONET 103.65M` + `N8` 100K unseen, `MiniLM K1`, `fineweb-jina`, `jina30m`, `wiki-minilm`, 3 seeds).
- **Decision Rule `G-TOP` (locked):** Replace `N6` completely as the universal 2D & 3D `basemap.recipe` default if the finalist runs in **$\le 120\text{ s}$**, stays within **`0.5 pt`** of `N6` on `wide@15..2000` and `B15`, comes within **`1.0 pt`** (or beats `N6`) on `wide@10,000`, `B@10,000`, and `spearman_global` across Dev & Test, and eliminates `L2`'s `-2.8 pt` `@2k` drop on `fineweb-jina`. If no network-free finalist comes within `1.0 pt` at `10,000` in 3D, ship the winner as default `--top dreams`/`--umap` AND promote `net-c100` (25-min centroid MLP trainer) into `basemap/recipe/train_top.py` so zero campaign dependencies remain.

---

## Stage S3: `Recipe v2` Bug Fixes, Determinism, & Targeted Algorithmic Ablations (`~3.0 GPU-h`, `~23 CPU-h`)

### S3.1 Mandatory Engineering & Bug Fixes in `basemap/recipe/`
1. **Scale-Invariant Outskirt Geometry (`update.py:213-382`):**
   - Define `r_unit = float(np.median(rrad_t0[rmass_t0 > 0]))`. Express `shell_margin`, `t0_clearance`, `target_nn`, `radius_clamp`, `dock_dist` gap, and `clearance` bonus scale as dimensionless multiples of `r_unit` (with 2D perimeter scaling vs. 3D surface scaling).
   - Add `test_update_scale_invariance` asserting identical routing, cluster IDs, `B@k`/`wide@k`, and coordinates equal to `s * Y_1` (`rtol=1e-5`) across `s ∈ {0.01, 1.0, 100.0}` in 2D and 3D.
2. **Per-Component Mutual-kNN Routing + Hubness-Aware Outskirt Criterion (`update.py:221-264`):**
   - Partition `C_nc` into connected components on its mutual-5NN graph before routing so mixed batches (`familiar + near-novel + multiple OOD domains`) route each component independently rather than collapsing into one median and one joint PCA island.
   - Upgrade component novelty scoring on **Tier 1 Dev** using **CSLS anti-hubness** (`0284-hubness-high-dimensional-data.md`) + local $T_0$ coarse-radius ratio `d15_t0 / rad15_t0` + `uniq_top1_ratio` hub-collapse detection (eliminating the hard `2.5` cliff).
   - Fix `step_update` container IDs (`__main__.py:631-636`): `interior_1c` rooms inherit nearest $T_0$ container (splitting giants $>2.5\times$ median); outskirt island families get dedicated container IDs.
3. **Overloaded Existing-Cell Child Splitting + 500K Hypergeometric Pre-Screen (`update.py`):**
   - Port `overload_factor = 2.0` child splitting (`r4_d2_fit_all.py:303-359`): when arriving non-novel rows push an existing cell past `max(2.0 * med_cell_mass, 512)` and `added >= 0.5 * old_mass`, fit `2..8` spherical k-means children on the arriving rows and chain them inside that parent cell's `0.45` ball (`par[:, 0] = parent_id`), keeping **100.0% of existing $T_0$ rows and centroids bitwise untouched**.
   - When `len(X_arr) > 1_000_000`, run a `500,000`-row uniform subsample pre-screen (`0.5 * fit_all_margin`); if `0` candidates pass, skip full-batch `fit_all` k-means.
4. **Bitwise Deterministic GPU `spherical_kmeans_minibatch` & Direct Float64 Local Gram:**
   - Replace CUDA `index_add_` (`centroids.py:229`) with `argsort(best_i, stable=True)` + deterministic `float64` segmented reduction; verify `100.0%` bitwise-identical centroids and `0.0` row displacement across repeated CUDA runs.
   - Compute `(a_i - a_0)·(a_j - a_0)` and `(a_i - a_0)·(q - a_0)` directly in `float64` in `place.py`.

### S3.2 Controlled Algorithmic Ablations on Dev (`G-PLACE` & `G-SURG`)
1. **Ablation S3-A — Curing Fractal Micro-Bead Clumping (`place.py`):**
   - Compare `A0` (current `scale2` + isotropic `0.45 * 1-NN_gap`), `A1` (volume-equalizing radial power $r^{1/m}$ inside `0.45 * 1-NN_gap`), and `A2` (directional Voronoi half-bisector radius `0.42 * min_{o·(y_j-y_0)>0} ||y_j-y_0||^2 / (o·(y_j-y_0))` over 32 map neighbors + volume power, strictly inside the Voronoi cell) on 2D & 3D Dev (`MONET 19.3M` & `MiniLM 84.7M dev`).
   - **Gate `G-PLACE`:** Adopt `A1` or `A2` if depth-13 `over64_share` drops by **$\ge 25\text{ pp}$** while `B@15`, `B@100`, and `wide@15..400` lose **$\le 0.30\text{ pt}$**.
2. **Ablation S3-B — Closing Surgery Mid-Range (`wide@100..400`) Gap & Testing `nested-4m`:**
   - `B1` (**Coarse Anchor Local Relaxation**): 60 steps (`< 50 ms`) of anchored SMACOF / partial CNE relaxation on `k_nc <= 128` new `interior_1c` coarse anchors against their 15-NN frozen $T_0$ coarse anchors + smooth `obs_rad` barrier. Adopt if `Tier 1` (1-shot + 8-wave) and `bl250k` dev `B@100..400` / `wide@100..400` gain **$\ge +1.0\text{ pt}$** with zero loss $>0.2\text{ pt}$ elsewhere.
   - `B2` (**Chained `nested-4m` `c99-18-15`**): Test nested children (`min(16, rows // 10)`) on `MONET 19.3M` + `Tier 1` surgery. Adopt if it matches/beats flat `c20`/`c21` while shrinking client index $\ge 4\times$.
3. **Cross-Encoder Text Dev Calibration & 3-Seed Finalist Check (`S3-C`):**
   - Test `fit_all` novelty filtering on **`OpenAlex 4M` Dev** (2 withheld dev fields + 1 all-familiar dev batch, disjoint from Stage S5's 18.25M test fields) alongside `Tier 1 MONET Dev` to compare raw `c_cand - cos1 >= 0.033` against cone-normalized relative residual gain `(c_cand - cos1) / max(1.0 - median_cos1_t0, 1e-4) >= rel_margin`; adopt relative normalization if raw `0.033` leaks `> 5%` familiar rows or misses `> 15%` withheld-field rows on `OpenAlex 4M` Dev.
   - Verify the final chosen `Recipe v2` configuration across **3 Dev seeds (`0, 1, 2`)** on `Tier 1 MONET` and `OpenAlex 4M` Dev before freezing `Gate G1`.

**Freeze Point (`Gate G1`):** Write `FROZEN_RECIPE_V2` + `FROZEN_RECIPE_V2_SHA256` in `basemap/recipe/config.py` and commit before running Stages S4–S5.

---

## Stage S4: Fair 1:1 External Baselines Benchmark (`~5.5 GPU-h`, `~35 CPU-h`)

Every method is fitted **strictly on the exact same input rows** (`1:1` data parity — zero full-corpus slice leakage!), scored on **both in-map transductive and held-out OOS queries** across **3 seeds (`0, 1, 2`)** with 1,000-bootstrap CIs:

1. **15-Anchor Local Placement (`T6-v2`):** Add **Joia et al. (2011) `LAMP`** (raw and `0.45`-ball-bounded) to the 3×4M `T6` placement table (`OpenAlex 4M`, `MiniLM 4M`, `MONET 4M`).
2. **4M Matched Static + OOS Benchmark (`monet4m`, `minilm4m`, `openalex4m` × `2D & 3D` × `3 seeds`):**
   - `basemap.recipe v2` (built *from scratch* on the 4M vectors, exact + client PQ/nested OOS),
   - `cuML` GPU UMAP with **both** `(init='random', n_epochs=2000)` and `(init='spectral', n_epochs=500)`, tested with exact fp32 GPU 15-NN graph feed AND `cuvs` `nn_descent` + `.transform()` OOS,
   - `umap-learn 0.6` full 4M (`compatibility_layout=False, init='recursive', optimizer='adam'`) + `.transform()` OOS,
   - **`h-NNE` (Sarfraz et al., CVPR 2022, `hnne`, 2D & 3D)** + `hnne.transform()` OOS,
   - `e-means` + Top + `LAMP`,
   - **`Parametric UMAP` & `ParamRepulsor` (NeurIPS 2024)** trained on the matched 4M 15-NN graph (`650k` updates).
3. **18M–20M Corpus-Scale Static Head-to-Head (`MONET 19.33M` & `OpenAlex 18.27M`):** `basemap.recipe v2` vs. `cuVS Out-of-Core GPU UMAP` (`0197`) and `h-NNE` (measuring wall time, peak RAM/VRAM, `B@k`, `wide@k`, $T(k)/C(k)$, `spearman_global`).
4. **Incremental / Continual Update Baselines (`Tier 1` 19.33M & External Arrivals, 3 Seeds):**
   - `Arm 0` Frozen append, `Arm 1` `basemap.recipe v2` Local Surgery, `Arm 2-CL` **Continual Parametric MLP with Coordinate-Distillation Replay** ($\mathcal{L}_{\text{UMAP}} + \lambda_{\text{keep}} \|f_\theta(x_{\text{old}}) - f_{\theta_0}(x_{\text{old}})\|_2^2$, $\lambda_{\text{keep}} \in \{1, 10, 100\}$), `Arm 3` `UMAP 0.6 .transform()` + LION-style outlier ring, and `Arm 4` Full from-scratch rebuild.

---

## Stage S5: Sealed Multi-Seed Confirmation Matrix (`~6.0 GPU-h`, `~45 CPU-h`)

Using locked `FROZEN_RECIPE_V2_SHA256` with zero tuning:

1. **Vision Multi-Seed, Multi-Order, & Mixed-Batch Confirmation (`19.33M` MONET, 2D & 3D, Seeds `0, 1, 2`):**
   - **7-Dataset Sequence (Forward + Reverse, 3 seeds):** Report `B@k`, `wide@k`, `wide_t0@k`, PCA-768 vs. 1,536-d DINOv2 truth, order spread, `100.0%` $T_0$ unmoved share, and GPU replay bitwise determinism.
   - **Unseen Arrival Suite (3 seeds):** `Places365` (`1.80M`), `Quick, Draw!` (`517.5K` — checking whether the `2.479` cliff is resolved without coastal tuning leakage), `Met`, plus `SigLIP 2` (`2.01M` MONET + `1.08M` BL).
   - **4-Way Mixed Batch (3 seeds):** Single `update` call concatenating `200K familiar MONET + 100K bl250k + 100K gz2 + 100K nih_cxr`, verifying independent routing of familiar cells, interior near-novel pockets, and two distinct coastal islands.
2. **Native-Encoder Text Local Surgery Confirmation (Seeds `0, 1, 2`):**
   - **OpenAlex 18.25M (`openalex-search-20261122` Qwen3-1024d & `j/openalex` DenseOn):** Pre-2023 base (`~14.5M`) + chronological `2023`, `2024`, `2025–2026` arrivals, plus a 3-subfield withheld arrival; score `B@k`, `wide@k`, `wide_t0@k`, and field/topic purity vs. full rebuild.
   - **MiniLM 42M (`wiki-minilm` + `/data/embeddings/`):** Sequential arrivals of `common-corpus-code`, `bluesky-5m` (`500K`), `common-corpus-danish`, `common-corpus-latin`, and `common-corpus-cebuano`.
3. **103.65M End-to-End CLI Confirmation (2D & 3D):**
   - Run `python -m basemap.recipe` (`init` -> `top` -> `chain` -> `rows` -> `rooms` -> sequential `update` with the 9 `world104` collections -> `score` on `4,096` in-map + `100,000` unseen `newimg-rows.npy`), confirming max cell occupancy stays bounded (`<< 65,535`, resolving NIH's `41,603` pile-up) and 2D unscaled CLI coordinates work cleanly.

---

## Stage S6: Literature Bank Completion & Package Consolidation (`0 GPU-h`, `~6 CPU-h`)

1. **Add Primary Literature Notes (`0323`–`0332`) in `latent-labs/research/markdowns/` & Index in `research/README.md`:**
   - Expand `0236-h-nne.md` and `0261-dreams-global-regularization.md` with full equations and comparisons;
   - Add `0323-landmark-mds-isomap.md`, `0324-plmp-loch-piecewise-linear-dr.md`, `0325-lion-tsne-outlier-oos.md`, `0326-fujiwara-streaming-dr.md`, `0327-mental-map-overlap-removal.md`, `0328-bubble-and-voronoi-treemaps.md`, `0329-lof-and-stream-novelty-clustering.md`, `0330-dynamic-drift-vector-indexes.md`, `0331-umap-06-recursive-coarsening.md`, and `0332-sedlmair-2d-vs-3d-scatterplots.md` (checking `ls research/markdowns/ | sort | tail` first to avoid number collisions).
2. **Self-Contained `basemap/recipe/` Promotion & Final Report:**
   - Promote client `pq64-d50` / `nested-4m` lookup (`client` & `query` subcommands) and the winning `top` implementation into `basemap/recipe/`.
   - Run `pytest`, generate all tables via `scripts/build_v2_tables.py`, write `latent-labs/research/campaigns/recipe-v2-20261129/report.md` (with per-stage pages `s1`–`s5`), mirror sanitized notes to `latent-basemap` worktree, and append a summary entry to `latent-labs/logs/topics/basemap.md`.

---

## Stop Gates & Resource Limits

- **Hard Stop & Report Immediately On:** Any kernel line matching `nvidia_uvm`, `soft lockup`, or `general protection`; `/data2` free space `< 250 GiB` or `/data` `< 150 GiB`; GPU VRAM free `< 1 GiB` during allocation; total budget reached (`20 GPU stage-hours`, `160 CPU core-hours`, `100 GiB` new scratch, `24 hours` wall clock); or any table/settings SHA-256 mismatch.
- **Do NOT Stop On:** A candidate arm missing a pre-registered gate (`G-TOP`, `G-PLACE`, `G-SURG`) or a baseline OOMing (e.g., `h-NNE` at 19.3M). Record the exact failure/miss, apply the pre-registered fallback rule, and continue to completion.

---

## Prompt for the executing agent

```text
Run the research plan at
<lab-notes>/guides/plan-basemap-recipe-v2-20261129.md
from Stage S1 through Stage S6 in order, write the full campaign report at
<lab-notes>/research/campaigns/recipe-v2-20261129/report.md
(plus per-stage learning pages s1..s5 and a dated entry at the top of
<lab-notes>/logs/topics/basemap.md), and stop only at completion
or a hard stop gate. Run unattended: no interim check-ins.

Read first:
1. <lab-notes>/AGENTS.md and coordination/README.md
2. <lab-notes>/guides/plan-basemap-recipe-v2-20261129.md in full
3. <repo>/README.md and basemap/recipe/*.py
4. Recent 2026-11-28/29 entries in <lab-notes>/logs/topics/basemap.md

Non-negotiable rules:
- Work in a new git worktree <repo>
  on branch recipe-v2-20261129. Never touch ~/code/latent-hunt-lab*, /data2/hunt-lab/
  (strictly read-only), or earlier campaign output folders.
- Put all scratch and outputs under /data2/latent-basemap-research/recipe-v2-20261129/.
- Register and heartbeat your own coordination/gpu-recipe-v2-20261129.json before any
  GPU work; one GPU job at a time, 26 GiB VRAM cap; run long jobs via systemd-run --user
  with MemoryMax=96G and 3x forecast timeout.
- In Stage S2, verify umap.__version__ >= '0.6' and explicitly set compatibility_layout=False
  for all UMAP 0.6 arms so it never silently falls back to 0.5.x.
- Enforce strict Dev vs. Confirmation separation: freeze FROZEN_RECIPE_V2_SHA256 at the end
  of Stage S3 before running any Stage S4 or S5 confirmation benchmark.
- Every number in every markdown table must be emitted by scripts/build_v2_tables.py with
  verified SHA-256 provenance. Commit locally by path after each stage; do not git push.
```
