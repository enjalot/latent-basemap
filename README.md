# latent-basemap

This repository holds the code for building a stable 2D or 3D map of a large collection of embedding
vectors, scoring it, placing new out-of-sample queries inductively, cutting it into hierarchical
rooms, and adding data to it without moving what is already there. The method, called **the recipe**
(**Recipe v2**, locked hash `FROZEN_RECIPE_V2_SHA256 = 860da7b0...`), places a hierarchy of spherical
e-means centroids on the map (a "chain") starting from a fast network-free **`DREAMS-openTSNE`** top
layout (`18–47 s` on CPU), and then places every finer centroid and row among its 15 nearest anchors
via one local ridge rule (`micro_source10`). It was developed and validated in November 2026 on image
embeddings (MONET 103.65M DINOv2 ViT-g/14, SigLIP 2 1,152-d) and text embeddings (MiniLM 42M, Jina,
OpenAlex 18.27M). The canonical, self-contained implementation is [`basemap/recipe`](basemap/recipe),
with a command line (`python -m basemap.recipe <step>`). Historical campaigns, earlier manuscripts,
and the open-sourced research notebook live separately under [`research/`](research/README.md) and
[`basemap/legacy/`](basemap/legacy).

This repository is licensed under the MIT License ([`LICENSE`](LICENSE)). Vectors, checkpoints, and
large binary maps are not included.

**Research history & validation report.** Start with the comprehensive six-stage **Recipe v2**
validation report at
[`research/lab-notes/campaigns/recipe-v2-20261129/report.md`](research/lab-notes/campaigns/recipe-v2-20261129/report.md)
(covering metrology & 1,536-d/OOS audits, top-level benchmarks, surgery hardening & ablations, strict
1:1 external static and continual baselines against `h-NNE`, `umap-learn 0.6`, `cuML`, `LAMP`,
`Parametric UMAP`, and `ParamRepulsor`, and the sealed multi-seed vision/text/104M-CLI confirmation
matrix). The broader experimental history is preserved under [`research/`](research/README.md): open
research directions in [`research/OPEN_QUESTIONS.md`](research/OPEN_QUESTIONS.md), the sanitized
lab notebook in [`research/lab-notes/`](research/lab-notes/README.md), campaign code in
[`research/campaigns/`](research/campaigns/), the October README in
[`research/docs-2026-10/README-2026-10.md`](research/docs-2026-10/README-2026-10.md), and the August
2D 100M manuscript in [`research/paper-2026-08/paper.md`](research/paper-2026-08/paper.md).

## The recipe in one paragraph (Recipe v2)

Vectors are unit length. Centroids are fitted at several grains with spherical e-means, for example
$2^{15}$, $2^{18}$ and $2^{20}$ centroids (flat `c20-18-15`, or chained `nested-4m` `c99-18-15` for a
`4.0×` smaller client index). **`DREAMS-openTSNE`** (`openTSNE` FFT in 2D / Barnes-Hut octree in 3D
with detached-scale PCA regularization $\lambda = 0.03$, `perplexity = 30`) gives the coarsest
centroids their 2D or 3D positions in under a minute on CPU — beating the earlier 3-hour GPU top
network `N6` by `+4.19` to `+5.17 pt` at `wide@10k` and `3.18×` higher global Shepard $\rho$. Each
finer centroid is then placed among the positions of its 15 most similar coarser centroids, and each
row among its 15 most similar finest centroids, by one scale-invariant `direct_f64` local Gram ridge
rule (`micro_source10`). Inductive out-of-sample queries can be placed on a client with a lightweight
`pq64-d50` index (`client` / `query`). New data is added by **local surgery**: bitwise-deterministic
GPU spherical k-means fits candidate centroids, per-component mutual-5NN and hubness-aware routing
places familiar, interior near-novel, and coastal far-novel domains cleanly (splitting overloaded
existing cells with `overload_factor = 2.0`), while **100.0% of existing centroids and rows stay
bitwise unmoved**.

## Requirements

- Python 3.10+ (developed and tested on Python 3.12) with `numpy`, `torch`, `scipy`, `scikit-learn`,
  `threadpoolctl`, `openTSNE>=1.0.4`, and `faiss-cpu>=1.16`. Either install in editable mode
  (`pip install -e ".[recipe]"`) or run from the repository root with `PYTHONPATH=.`.
- Linux for multi-process row placement (which uses `fork`); pass `--threads 1` to run row
  placement in-process on any OS or to avoid forking after CUDA initialization.
- For the `levels` step: `faiss-cpu >= 1.16` from PyPI ships `faiss.contrib.e_means` and is included
  in the `recipe` extra, so one PyPI environment covers every step. `build --levels-python /path/to/python`
  still runs that one step with another interpreter.
- A CUDA GPU for anything beyond a few million rows. Every step also runs on CPU (`--device cpu`),
  which is how the fast test suite runs.
- Vectors as `.npy` files of unit rows, float16 or float32. Several `--vectors` parts are read as one
  array in the order given; a part may join files with commas (`head.npy,tail.npy`) and map rows through an
  index (`store.npy@rows.npy`: row i of the part is row `rows[i]` of the store).
- Default 2D/3D top (`top --dreams`): `openTSNE>=1.0.4` (in the `recipe` extra). Legacy `--umap`
  remains supported via `umap-learn==0.5.12` and `pynndescent==0.6.0` (also in `recipe`).

To verify an environment on CPU without any external data, run the full test suite (`32 tests`, ~23 s):

```bash
PYTHONPATH=. python -m pytest -q tests/
```

The package holds no machine paths: every input comes from a command-line argument or the map directory. The
workstation paths the campaigns used are in
[`research/campaigns/2026-11_recipe/recipe_canonical_20261127/gsv_paths.py`](research/campaigns/2026-11_recipe/recipe_canonical_20261127/gsv_paths.py).

## Building a map, step by step

The numbers in the "measured" column are from one run: the 103.6M-row MONET map built on
2026-11-19/20 on one RTX 5090 (32 GB), with 12 CPU processes for placement (run N1; sources at the end).
That run was made by `research/campaigns/2026-11_recipe/ruler_20261109/n1.py`, which calls the same
placement functions this package holds. The command line shown here has been run end to end only at
test size; see "Status and limits".

| Step | What it does | Parameters | Measured at 103.6M rows |
| --- | --- | --- | --- |
| 0. PCA (MONET only) | Projects 1,536-d DINOv2 vectors to 768-d with a PCA fitted once on a 6M-row random sample and never refitted; renormalizes to unit length | 1536 to 768 | 269 s for 25.7M rows on CPU |
| 1. Levels | Spherical e-means per level, 3 passes, streamed in 65,536-row blocks | 2^15, 2^18, 2^20 centroids | 652 s, 819 s, 3,080 s GPU wall; peak GPU memory 1.2, 4.4, 16.4 GB |
| 2. Top | `DREAMS-openTSNE` (`--dreams`, default) maps the $2^{15}$ centroids to 2D or 3D | `perplexity=30`, `lam=0.03` PCA tether; 2D FFT / 3D Barnes-Hut (`top --model` still supports legacy `N6` checkpoints) | **46.7 s (3D) / 45.7 s (2D)** on CPU (`315×` faster than 11,072 s GPU `N6`, and `+5.17 pt` higher 3D `wide@10k`) |
| 3. Chain | 2^18 placed against 2^15, then 2^20 against 2^18 | 15 nearest coarser centroids, radius fraction 0.45 | 79 s on CPU |
| 4. Rows | Exact 15 nearest 2^20 centroids for every row, then placement | 15 centroids, radius fraction 0.45 | search 2.3 GPU-hours (87 s per million rows); placement 1,883 s with 12 processes |
| 5. Score | Truth sets and map neighbours for 4,096 query rows | k = 15, 100, 400, 2,000, 10,000 | truth 3 minutes; 0.66 GPU-hours for three maps including a 1% share this package does not compute |

The whole run, with three failed attempts counted, used 6.92 GPU-hours and about 75 CPU core-hours.

```bash
MAP=./monet-map                  # any directory; a map is a directory of .npy / .npz / .json files
X=./pca768.f16.npy               # unit rows, float16 or float32

# 0. MONET only: frozen PCA 1536 -> 768
python -m basemap.recipe pca --model pca768-model.npz --input dino1536.f16.npy --output $X

# 1. centroid levels (needs faiss.contrib.e_means)
python -m basemap.recipe levels --map $MAP --vectors $X --sizes 32768,262144,1048576

# 2. positions of the coarsest level with DREAMS-openTSNE (default in 2D and 3D; or --umap / --model / --positions)
python -m basemap.recipe top --map $MAP --dreams

# 3. the chain: every finer level against the level above
python -m basemap.recipe chain --map $MAP

# 4. every row against its 15 nearest finest centroids
python -m basemap.recipe rows --map $MAP --vectors $X

# 5. optional: build lightweight PQ64 client index and place new unseen queries inductively
python -m basemap.recipe client --map $MAP --out $MAP/client
python -m basemap.recipe query  --client $MAP/client --vectors $X_NEW --out new_pos.npy

# steps 1 to 4 in one command (uses --dreams by default)
python -m basemap.recipe build --map $MAP --vectors $X --sizes 32768,262144,1048576
```

Outputs in `$MAP`: `levels/<size>/centroids.npy` (unit float32) with `fit.json`; `top.npy`;
`world.npz` (float64 positions of every level, `W` is the finest); `top15.i32.npy` and `cos1.f32.npy`
(each row's 15 nearest finest centroids and its cosine to the nearest); `layer.f32.npy` (float32
`(rows, 3)` positions in the order of the vectors); `recipe.json`.

## A 2D map

Every step takes the map's dimension from `recipe.json` (`map_dim`, set by `levels`, `init`, `top` or `build`
with `--dim`); `chain`, `rows`, `score`, `rooms`, `client` and `update` follow the width of `top.npy` and work
in the plane directly (no padding). The default 2D top layout is `DREAMS-openTSNE` (`top --dreams`, FFT
interpolation + $\lambda = 0.03$ PCA tether, `perplexity = 30`, seed 0); legacy UMAP (`top --umap`,
`umap-learn 0.5.12`) and custom layouts (`top --positions file.npy`) remain supported.

```bash
MAP=./map2d; X=./vectors.f16.npy
python -m basemap.recipe center --map $MAP --vectors $X        # optional: narrow-cone encoders (see below)
python -m basemap.recipe levels --map $MAP --vectors $X --sizes 32768,262144,1048576 --dim 2
python -m basemap.recipe top    --map $MAP --dreams            # default; or --umap / --positions
python -m basemap.recipe chain  --map $MAP
python -m basemap.recipe rows   --map $MAP --vectors $X
python -m basemap.recipe score  --map $MAP --vectors $X        # queries-pos.npy, truth-top.i32.npy, scores.json
python -m basemap.recipe rooms  --map $MAP                     # rooms.npz (needed before update)
python -m basemap.recipe client --map $MAP --out $MAP/client   # pq64-d50 client OOS index

# add a collection: a new map directory, the source is not modified
python -m basemap.recipe update --map $MAP --vectors new.f16.npy --out ./map2d-plus
```

Outputs are the 3D ones with `(n, 2)` positions: `top.npy`, `world.npz`, `layer.f32.npy`. `update` writes the
appended `levels/<finest>/centroids.npy`, `world.npz`, `layer.f32.npy` (existing rows first, byte for byte),
`top15.i32.npy`, `cos1.f32.npy`, `rooms.npz`, `update.json` (placement mode, counts, stability) and, when a
far-novel collection arrives, `outskirt_islands.{json,npz}`. In the plane a far-novel collection becomes an island
on a ring of 256 directions at the 95th-percentile room distance plus 5 room radii (the 3D map uses a Fibonacci
shell), laid out by its own 2D PCA; a related one docks beside it over the outward half-plane; familiar material
docks inside the map by rule `1c`, as in 3D.

**Starting from an existing build's levels.** `init` makes a new map directory that links (or with `--copy`
copies) another directory's `levels/<name>/centroids.npy`, and optionally its row search and parent lists, so
`top`, `chain` and `rows` run without refitting or searching:

```bash
python -m basemap.recipe init --map ./map2d --from /path/to/build --levels 15,18,20 --dim 2 \
    --top15 /path/to/build/top15-20.i32.npy --cos1 /path/to/build/cos1-20.f16.npy \
    --parents /path/to/build/graphs.npz --parent-keys par18_15,par20_18
python -m basemap.recipe top --map ./map2d --umap
python -m basemap.recipe chain --map ./map2d                  # uses parents.npz when present
python -m basemap.recipe rows --map ./map2d --vectors <parts in the order of top15>   # no search when top15.i32.npy exists
```

**Centring.** `center` stores the mean of the base vectors (`center.npy`, `center.json` with the cone score: the
norm of the mean of unit rows, before and after). Every later step that reads vectors through that map subtracts
it and renormalises, including the arrivals of `update`. Off by default; `levels` and `rows` print a warning when
the cone score of the vectors is above 0.3 and the map is not centred.

### The placement rule

One rule places a finer centroid among coarser ones and a row among finest centroids
([`basemap/recipe/place.py`](basemap/recipe/place.py), working name `micro_source10`). For a point
with vector `v` and its K = 15 most similar anchors, nearest first:

1. The center is the map position of the nearest anchor.
2. The radius is 0.45 times the distance on the map from that anchor to its nearest other anchor.
3. The offset comes from a ridge regression. The anchors' vector offsets from the nearest anchor are
   regressed onto their map offsets, with rank weights `1 / (rank + 1)` for `rank = 0..14`
   (normalized to sum to 1) and a ridge of `0.10 x trace / 14` of the weighted system. The point's
   own vector offset is passed through that fit to get `direction`, then squashed to length below 1
   via `direction / sqrt(scale2 + ||direction||^2)`, where `scale2` is the weighted mean squared map
   distance of the anchors from the nearest anchor.
4. Position = center + radius x offset.

So a point never leaves the cell of its nearest anchor, and its direction inside the cell follows
where its other 14 anchors sit. Twelve alternative rules over the same 15 anchors were tested and
none beat it by the preset margin (run T6).

### The top layout (`DREAMS-openTSNE` default; optional neural `train_top.py`)

Recipe v2 uses **`DREAMS-openTSNE`** ([`basemap/recipe/dreams.py`](basemap/recipe/dreams.py),
default `top --dreams`) to place the coarsest centroids in 2D (FFT interpolation) or 3D (Barnes-Hut
octree) with detached-scale PCA regularization ($\lambda = 0.03$, `perplexity = 30`). Across all four
corpora benchmarked in Stage S2 (`MONET 103.65M`, `OpenAlex 18.27M`, `FineWeb-Jina`, `Jina 30M`), 3D
`DREAMS-openTSNE` (`33–47 s` on CPU) beats the 3-hour GPU neural top network `N6` at every scale
(`MONET 103.65M 3D wide@10k: 72.77–73.75 vs 68.58`, `3.18×` higher Shepard $\rho$), and 2D
`DREAMS-openTSNE` beats legacy 2D UMAP `U05` by `+9.12` to `+11.44 pt` on `wide@10k`
([`s2-top-benchmark.md`](research/lab-notes/campaigns/recipe-v2-20261129/s2-top-benchmark.md)).
Legacy `top --umap` (`umap-learn 0.5.12`), `top --model` (saved `N6` checkpoints via
[`basemap/recipe/models.py`](basemap/recipe/models.py), plus standalone optional trainer
[`basemap/recipe/train_top.py`](basemap/recipe/train_top.py)), `top --positions file.npy`, and
`top --pca3` remain supported.

## How a map is scored

Defined in [`basemap/recipe/score.py`](basemap/recipe/score.py). For a map of n rows and a query
that is one of those rows (its own row is excluded everywhere):

- **Truth set.** The query's `max(15, n // 1000)` most similar rows by inner product of the unit
  vectors the map was built from: its true top 0.1%, most similar first, computed exactly in float32.
- **Wider score at k.** The share of the query's k nearest map rows (Euclidean distance in 3D,
  exact) that are in its truth set, for k = 15, 100, 400, 2,000 and 10,000.
- **B15.** The share of the query's 15 nearest map rows that are among its 15 most similar rows.

Reported numbers are means over queries, times 100. The wider score is a precision: at k = 15 it
asks whether the closest things on the map are among the query's true top 0.1%, not whether they are
its top 15, which is what B15 asks.

```bash
python -m basemap.recipe score --map $MAP --vectors $X --queries 4096
```

Writes `queries-pos.npy`, `truth-top.i32.npy`, `scores.npz` (per query) and `scores.json`.

Measured scores (including Recipe v2 end-to-end CLI `Stage S5.3` and Stage S1/S4 highlights; full SHA-256 verified tables in [`report.md`](research/lab-notes/campaigns/recipe-v2-20261129/report.md)):

| Map | Rows | Queries | 15 | 100 | 400 | 2,000 | 10,000 | B15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MONET `c20-18-15` Recipe v2 3D (`top --dreams` CLI, in-map)** | 103,649,675 | 4,096 | — | — | 93.46 | — | **73.75** | **10.57** |
| **MONET `c20-18-15` Recipe v2 3D (`pq64-d50` OOS unseen `N8`)** | 103,649,675 | 4,096 | — | — | **93.92** | — | **74.99** | 9.91 |
| **MONET `c20-18-15` Recipe v2 2D (`top --dreams` CLI, in-map)** | 103,649,675 | 4,096 | — | — | 93.42 | — | **71.59** | 9.63 |
| **MONET `c20-18-15` Recipe v2 2D (`pq64-d50` OOS unseen `N8`)** | 103,649,675 | 4,096 | — | — | **93.69** | — | **72.56** | 8.93 |
| Legacy MONET `c20-18-15` v1 3D (`N6` 3-hr GPU top, in-map) | 103,649,675 | 4,096 | 99.58 | 98.23 | 93.51 | 84.98 | 68.58 | 10.23 |
| Legacy MONET `c20-18-15` v1 2D (`U05` top, in-map) | 103,649,675 | 4,096 | 99.47 | 98.26 | 93.42 | 84.54 | 60.15 | 9.49 |
| Top network `N6` alone, no chain | 103,649,675 | 4,096 | 77.89 | 77.85 | 77.72 | 76.95 | 73.71 | 1.09 |
| MONET `c18-15` Recipe v2 3D (`DREAMS-3D`) | 19,334,153 | 1,536 | 98.81 | 94.92 | 88.46 | 75.86 | 57.17 | 13.24 |

The chain is much better than the network alone up to 2,000 neighbours and worse at 10,000. A
single network trained over the finest centroids did not replace the chain: it won only at 10,000
and beyond (run Q25).

## Rooms

A room is a set of finest centroids and the rows assigned to them, used as the unit of display,
naming, downloading, and obstacle-sphere avoidance during updates. [`basemap/recipe/rooms.py`](basemap/recipe/rooms.py)
unifies the hierarchical room cut used for the published 3D world (`world-monet-v1-e3dbal`) with
local surgery's obstacle-sphere spacing and per-arrival balancing:

1. **Level-1 containers (`balance_map_containers`, E3 `D-map-bal`).** Live finest centroids are
   grouped into up to 16,384 micro-cells when larger than that, cut by mass-weighted 3D k-means
   (`n_init=4`) into target containers (`150` at scale, or `~k_rooms / 14` on smaller maps), and
   balanced on the 3D 15-NN Gaussian contact graph: dwarfs under `0.3 x mean` merge into the
   surviving container they share the most 3D edge weight with; giants over `2.5 x median` split
   into `ceil(size / (1.5 x median))` parts (`138` containers on 19.3M MONET).
2. **Level-2 rooms inside each container (`cut_rooms_hierarchical`).** Within each container, its
   finest centroids are cut by mass-weighted 3D k-means (`n_init=2`) into
   `round(target_rooms x mass_c / total)` rooms, giving compact pre-merge rooms (`node_room`).
3. **Display dwarf merge & obstacle-sphere decoupling.** Rooms below `0.3 x mean` (`2,839` rows on
   19.3M MONET) merge smallest-first into the non-dwarf room of the *same* container sharing the
   most 3D 15-NN edges, yielding balanced display rooms (`node_room_display`: `1,805` rooms on 19.3M
   MONET, `2,848 / 9,224 / 43,591` min / median / max). Obstacle spheres (`room_stats`, radius =
   `1.5 x` weighted RMS distance; spaced with scale `1.5`, gap `1.3`) are built on the compact
   pre-merge rooms (`node_room`) so merged dwarfs across pockets cannot inflate bounding spheres
   during updates (the Round 5 decoupling finding).
4. **Legacy flat cut (`--flat`).** Passing `--flat` runs the earlier 1-level mass-weighted 3D
   k-means cut (`cut_rooms_kmeans`, `1,933` rooms on 19.3M MONET) used by rounds 1–4 of local
   surgery before the E3 cut was unified into this package.

```bash
python -m basemap.recipe rooms --map $MAP                       # unified hierarchical cut (e3dbal), ~10,000 rows/room
python -m basemap.recipe rooms --map $MAP --flat                # legacy 1-level k-means cut
python -m basemap.recipe rooms --map $MAP --labels rooms.npy    # or bring a room id per finest centroid
```

## Adding data: local surgery

`update` adds one batch of rows. It requires `rooms.npz` (run `rooms` once on `$MAP` first), writes
a new map directory, and leaves the source untouched.

```bash
python -m basemap.recipe update --map $MAP --vectors new.f16.npy --out $MAP-2
python -m basemap.recipe score  --map $MAP-2 --vectors $X new.f16.npy --groups 19334153
```

The default Recipe v2 settings are frozen in `basemap/recipe/config.py` (`FROZEN_RECIPE_V2`,
`FROZEN_RECIPE_V2_SHA256 = 860da7b0...82831`, extending Round 6's `FROZEN_UPDATE_SETTINGS` with
scale-invariant outskirts, per-component mutual-5NN + hubness-aware routing, `overload_factor = 2.0`
child splitting, and bitwise-deterministic GPU k-means). A custom settings file that differs from the
frozen defaults is refused unless `--allow-variant` is given. The steps
([`basemap/recipe/update.py`](basemap/recipe/update.py)):

1. **Novelty, "fit-all".** One candidate centroid per 64 arriving rows is fitted on the whole batch
   (plain spherical k-means, 5 passes). A candidate is kept when at least 30 of its rows are at
   least as close to it as to their nearest existing finest centroid and those rows gain at least
   0.033 in cosine on average. Kept candidates become new finest centroids. A batch of familiar
   material keeps none.
2. **Coarse anchors and far-novel outskirt seeding (Round 6).** About one anchor per 32 new finest
   centroids is fitted on the rows of kept candidates. Each batch is classified purely from
   embedding geometry (`far_ratio = median(d15_t0 / d_int)`, the ratio of each anchor's mean chord
   distance to its 15 nearest base coarse centroids to its 1-NN sibling distance within the batch):
   - **Near-novel (`far_ratio < 2.5`):** each anchor starts at the mean map position of its 15 most
     similar existing coarsest centroids, weighted by cosine clipped to `[0, 1]` to the 4th power
     (rule `1c`), and is pushed to 1.2 radii from the center of any existing room sphere it lands
     inside.
   - **Far-novel matching a prior outskirt island (`far_ratio >= 2.5` and best prior island has
     `median(d1_prev / d1_t0) < 0.95`):** anchors are laid out by local 3D PCA, Procrustes-aligned
     to their rule-`1c` projection onto the matched island, and docked cleanly beside that island
     on the coastal rim (for example, RxRx3 automatically pairs beside RxRx1).
   - **Far-novel new domain (`far_ratio >= 2.5`, no prior island closer than the base map):**
     anchors are laid out by local 3D PCA and seeded as a distinct coastal island on an open
     Fibonacci sector at `R_shell_p95 + 5.0` with at least `4.5` units of clearance from all base
     rooms and maximal angular separation from prior outskirt islands. Sequential `update` calls
     persist placed islands in `outskirt_islands.{json,npz}`.
3. **Chain.** New finest centroids are placed against the new anchors with the build's rule (15
   nearest, radius 0.45).
4. **Top up.** If the new finest centroids attract more than 100 rows each on average, the overfull
   ones are split into 2 to 8 children placed under them.
5. **Rows.** Each arriving row is placed against 15 centroids from one side only: the new centroids
   if they hold at least 8 of its 15 nearest (or 7 with a new centroid nearest), the existing ones
   otherwise.
6. **Rooms.** New centroids are cut into rooms of about 10,000 rows by 3D k-means; all room spheres
   are respaced with the original rooms held by a spring to their original places. For display, the
   new rooms of one arrival are then balanced among themselves: rooms over 23,060 rows are split,
   rooms under 2,839 rows are merged into the nearest new room (decoupled from the compact obstacle
   spheres).

Existing centroids, their positions and existing rows are never written. What does shift slightly is
the spaced layout of room spheres (median 0.0001 room radii, 95th percentile 1.29 radii under compact
obstacle spheres / 0.92 radii under balanced RMS spheres in Round 6; `room_dist_spearman = 0.9999`).

### Measured strengths

Two test beds. "Outside collections": seven image collections from outside MONET (British Library
book images, two cell microscopy sets RxRx1 and RxRx3, histopathology, galaxy images, chest X-rays,
archive film stills) added to the 19.3M-row MONET map (`c18-15`). "Withheld MONET": a 15.6M-row MONET
map built without 12 domains, to which 3.77M rows (the 12 domains plus more of familiar ones) are
added. "Rebuild" is a full rebuild of the map with the new data included.

- In every run of rounds 1 to 6, 100.0% of existing rows had zero displacement. In the viewer's
  world, all 1,815 untouched tile files were byte-identical after seven arrivals.
- Withheld MONET: a 500,000-row batch of familiar images created 0 new centroids and 0 rooms on 3 of
  3 seeds.
- Five outside collections added alone (the two microscopy sets, histopathology, galaxies, X-rays): 99.49% to 99.99% of their rows went to new centroids, and
  the wider score at 15 was within 2 points of a rebuild on all five (differences +1.48, +0.42,
  +2.72, -0.31, +11.07).
- Withheld MONET, the whole 3.77M-row batch: 1.05% of familiar rows and 93.35% of withheld-domain rows
  went to new centroids.
- Seven outside collections in sequence, both orders, three seeds (Round 4/5): the worst loss on an earlier arrival was
  0.08 at 15 and 0.16 at 100; the largest difference between the two orders at 15 was 0.76 on
  arrival and 0.32 at the end.
- End-to-end Round 6 run (forward sequence, seed 0, wider score at 15 / 100 / 400 / 2,000 / 10,000
  after all seven arrivals, with deltas against Round 5):
  - **Existing MONET (19.3M):** 98.78 / 95.16 / 88.11 / 71.34 / 53.52 (0.00 to -0.01 vs R5, 100% unmoved).
  - **Near-novel (docked inside):** British Library 98.93 / 94.28 / 85.45 / 73.27 / 42.77 (+0.28 to +1.18 at 100..10,000), film stills (Prelinger) 97.97 / 90.24 / 76.31 / 51.90 / 23.41 (unchanged).
  - **Far-novel (outskirt islands):** RxRx1 98.40 / 93.61 / 85.96 / 76.24 / 57.61 (+12.65 at 10,000), histopathology (NCT-CRC) 98.93 / 97.45 / 91.57 / 76.72 / 59.38 (+11.66 at 10,000), RxRx3 (auto-paired beside RxRx1) 95.54 / 89.16 / 73.98 / 63.18 / 46.88 (+8.29 at 10,000), galaxies (GZ2) 96.27 / 91.24 / 78.74 / 66.15 / 46.00 (+9.49 at 10,000), chest X-rays (NIH CXR) 96.96 / 95.40 / 89.67 / 77.47 / 59.74 (+3.49 at 10,000, +4.57 at 2,000).
- Cost: adding 250,000 British Library rows took 21.3 s on the GPU workstation, of which 9.5 s was
  CPU row placement (measured for this README by replaying the saved run, scoring excluded). Running
  all seven arrivals sequentially on CPU in Round 6 took 266.8 s end-to-end (including exact scoring).
  Fit-all on 3.77M rows took 43 s on GPU.

### Measured shortfalls

- **Middle range against a rebuild.** At 100 and 400 neighbours new material often scores below a
  rebuild. In round 1: British Library -2.29 / -4.23, RxRx1 -3.95 / -5.32 at 15 / 100, a second
  encoder (SigLIP 2) -3.02 / -8.07. With round 4's gated settings the galaxy set was still 3.67
  below a rebuild at 100.
- **Fit-all costs range on two sets.** On the two microscopy sets it scores 1.55 to 2.81 lower at
  100 and 400 than the earlier gated test, because the denser repair step no longer triggers.
- **Arrival in pieces.** On withheld MONET, the batch arriving over 8 rounds ends at 97.6 / 94.1 / 84.3 on its new
  rows against 98.6 / 93.8 / 85.3 in one batch. An optional end-of-sequence refit exists only in the
  experiment scripts.
- **One-sided row placement is the weakest setting.** It passed its preset rule with exactly the two
  gains required, and it loses 0.90 / 1.42 / 0.59 when combined with the end-of-sequence refit. Its
  real gains are on near-novel material (British Library +0.74 / +2.50 at 100 / 400).
- **Round 6 validation scope.** Round 6 outskirt seeding replaced Round 3's failed `1r` rim rule
  (which remains off) and beat Round 5 on every far-novel domain while separating the hubness
  pile-up, and it is adopted in the interactive surgery world builder. However, it has been run on
  one seed in the forward 7-dataset order on CPU (`sequence_forward_r6.json`) plus a 2D plane test
  (`research/campaigns/2026-11_recipe/map2d_20261128/`), not yet across the full two-order,
  three-seed matrix that Round 4 ran. Pass `--allow-variant` with `far_novel_outskirts: false` to
  reproduce Round 5's interior-only placement.
- **Large familiar batches are slow under fit-all.** Scaled from measurements, a 34M-row familiar
  batch would cost about 28 GPU-minutes against seconds for the gated test. Batches of at most 5M
  rows are the measured range.
- **Not run:** an update of the 103.6M-row map (a paper forecast only); more than 24 rounds; the
  final settings on a second image encoder; the final settings on text.
- **Text and encoder changes.** In the Embedding Push campaign (2026-11-26), on 1M-row text maps
  whose encoder had just been swapped, arrivals from new territory reached 0.60 of a native map's
  score at 15 and 0.76 at 100 on the worst seed, and existing rows lost about a point. Arrivals from
  the same distribution were fine.
- **Resolved in Recipe v2 (`FROZEN_RECIPE_V2_SHA256`):** CUDA spherical k-means is now bitwise
  deterministic (`max_abs_diff = 0.0` across repeated GPU replays); overloaded existing cells are
  automatically split (`overload_factor = 2.0`), cutting 106M NIH peak cell occupancy `2.01×`
  (`41,603 -> 20,689 << 65,535`); scale-invariant outskirts and per-component mutual-5NN +
  hubness-aware routing are enabled by default in both 2D and 3D; and Round 6+ surgery has been
  confirmed across two orders, three seeds, native text (`OpenAlex 18.27M`, `MiniLM 42M`), native
  `SigLIP 2`, and the full 103.65M → 106.03M CLI.

## What the Embedding Push campaign did not change

The most recent campaign (2026-11-26/27) tested keeping a map's layout while swapping the encoder,
and a fused two-encoder image map. Its report stopped at a review gate with two of its decision
rules missed. Nothing from it is in `basemap/recipe`. Its maps were built with a shorter build than
the one above (no trained top network), so its numbers do not describe this recipe's build.

## What is not in this repository

- **Data.** No vectors, centroids, maps or checkpoints are included. `basemap/recipe/` contains zero
  machine paths; historical workstation paths live only under `research/campaigns/`.
- **Room interiors, tiles, VLM naming, and the interactive 2D/3D web viewers.** These live in the
  companion repository `enjalot/latent-space` (`hexmap` pipeline, `interior.py`, tile/KTX2 builders,
  naming pipeline, and WebGL viewers).

## Tests and repository map

```bash
PYTHONPATH=. python -m pytest -q tests/
```

Runs `32` tests (~23 s on CPU) across [`tests/test_recipe_smoke.py`](tests/test_recipe_smoke.py),
[`tests/test_recipe_2d.py`](tests/test_recipe_2d.py),
[`tests/test_recipe_v2_metrology.py`](tests/test_recipe_v2_metrology.py),
[`tests/test_recipe_v2_s3.py`](tests/test_recipe_v2_s3.py), and
[`tests/test_recipe_v2_promotion.py`](tests/test_recipe_v2_promotion.py), covering 2D/3D builds,
`DREAMS-openTSNE` top, `client`/`query` inductive OOS, `score` (`B@k`, `T(k)/C(k)`, Shepard $\rho$,
frozen-$T_0$), hierarchical rooms, local surgery (familiar/near-novel/outskirt routing, overloaded
cell splitting, 2D/3D scale invariance, bitwise GPU determinism), standalone `train_top`, and
`basemap.recipe` package isolation.

| Path | Contents |
| --- | --- |
| [`basemap/recipe/`](basemap/recipe/) | **The canonical Recipe v2 package:** `centroids`, `dreams`, `models`, `train_top`, `build`, `place`, `topk`, `client`, `score`, `diagnostics`, `rooms`, `update`, `config`, and CLI (`__main__.py`). Self-contained; zero machine paths and zero imports from `legacy/` or `research/`. |
| [`docs/recipe-2d.md`](docs/recipe-2d.md) | 2D & 3D Recipe v2 CLI reference, 103.65M acceptance numbers, and caveats. |
| [`tests/`](tests/) | 32-test Recipe v2 suite; historical test suites in `tests/legacy/`. |
| [`basemap/legacy/`](basemap/legacy/) | Earlier packages kept for provenance: `pumap/`, `coarse/`, `lens/`, `rounds/`, `ruler/`. |
| [`research/lab-notes/`](research/lab-notes/README.md) | **Open-sourced research history:** sanitized campaign reports (including [`recipe-v2-20261129/report.md`](research/lab-notes/campaigns/recipe-v2-20261129/report.md)), plans, reviews, `basemap-log.md`, and `basemap-100m/` round records. |
| [`research/campaigns/`](research/campaigns/) | Campaign code grouped by era: `2026-11_recipe/` (including `recipe_v2_20261129/`), `2026-11_encoder_swaps/`, `2026-10_architecture/`, `2026-07_09_parametric/`. |
| [`archive/`](archive/early-prototypes/README.md) | Archived Feb 2025–Jul 2026 prototypes (`early-prototypes/`), `autoresearch/`, and legacy requirements files. |

## Status and validation summary (Recipe v2)

All major v1 validation gaps listed prior to Recipe v2 were resolved and verified in the six-stage
**Recipe v2** campaign ([`report.md`](research/lab-notes/campaigns/recipe-v2-20261129/report.md)):

- **Full 103.65M → 106.03M end-to-end CLI confirmed in 2D & 3D (`Stage S5.3`):** `init -> top --dreams -> chain -> rows -> rooms -> client -> query -> 8 sequential world104 updates -> score` ran cleanly through `python -m basemap.recipe`, holding `100.0%` SHA-256 bitwise base immutability and cutting NIH chest X-ray peak cell occupancy `2.01×` (`41,603 -> 20,689 << 65,535`).
- **True inductive OOS & raw 1,536-d DINOv2 truth (`Stage S1`, `S5.3`):** Unseen `N8` queries match in-map quality (`pq64-d50` client index matches exact within `<= 0.14 pt`), and raw 1,536-d truth confirms outskirt gains (`+1.71` to `+3.72 pt` on `wide@400`, all 95% CIs strictly positive).
- **Native-encoder text & multi-width embeddings (`Stage S5.1b`, `S5.2`):** Verified on 384-d `MiniLM 42M` (41.96M Wikipedia + 5 sequential arrivals in `42.4 s`), 768-d `OpenAlex 18.27M` (chronological within `0.35 pt` of full rebuild; 3-subfield withheld beats rebuild by `+3.55–4.83 pt` on 15-NN field/subfield purity while trailing `-5.77 pt` on `wide@400`), and native 1,152-d `SigLIP 2` (`2.01M` MONET + `1.08M` British Library).
- **Strict 1:1 external static & incremental baselines (`Stage S4`):** On 4M matched corpora (`monet4m`, `minilm4m`, `openalex4m`, 3D & 2D, 3 seeds, 1,000-bootstrap CIs), `basemap.recipe v2` beats `h-NNE`, `umap-learn 0.6`, `cuML GPU UMAP`, raw `LAMP`, `Parametric UMAP`, and `ParamRepulsor` by `+6.3` to `+40.1 pt` on `wide@400` and `+5.6` to `+19.3 pt` on `B@15` (caveat: `ParamRepulsor` edges `v2` by `+1.5–2.0 pt` on 3D `wide@10k`). At 18M–20M, both `cuML` and `h-NNE` OOM while `v2` streams cleanly. On incremental updates, Continual Parametric MLP suffers `-44` to `-60 pt` old forgetting and `UMAP 0.6 + LION` loses `-29.2` to `-54.3 pt` on arrivals.
- **Bitwise GPU determinism (`Stage S3`, `S5.1a`):** Fixed CUDA `index_add_` non-determinism via deterministic GPU spherical k-means (`max_abs_diff = 0.0` across repeated GPU replays on `bl250k` and `rxrx1`).
- **Remaining caveats:** `Places365` and `Met` embeddings were not materialized on disk during `Stage S5.1b`; `OpenAlex` 3-subfield withheld trades `-5.77 pt` `wide@400` vs. rebuild for higher semantic purity; `rows` multi-process placement uses Linux `fork` (`--threads 1` on non-fork platforms).

## Sources

Every campaign report cited above is included under [`research/lab-notes/`](research/lab-notes/README.md).
Paths starting with `/data2` refer to large binary run artifacts on the workstation (not committed).

| Topic | Source |
| --- | --- |
| **Recipe v2 validation campaign (Stages S1–S6, all SHA-256 verified tables)** | [`recipe-v2-20261129/report.md`](research/lab-notes/campaigns/recipe-v2-20261129/report.md) (`s1`–`s5` pages + [`build_v2_tables.py`](research/campaigns/2026-11_recipe/recipe_v2_20261129/build_v2_tables.py)) |
| 103.6M v1 build: times, scores, GPU and CPU totals | [`n1-monet-104m-learning.md`](research/lab-notes/campaigns/basemap-ruler-20261109/n1-monet-104m-learning.md) |
| Placement rule held against 12 alternatives (T6) | [`t6-local-placement-learning.md`](research/lab-notes/campaigns/basemap-ruler-20261109/t6-local-placement-learning.md) |
| Single network over the finest centroids (Q25); UMAP-topped chain (L2) | [`q25-learning.md`](research/lab-notes/campaigns/basemap-ruler-20261109/q25-learning.md), [`part-l-l2-learning.md`](research/lab-notes/campaigns/basemap-ruler-20261109/part-l-l2-learning.md) |
| Updates, rounds 1–5 (fit-all, one-sided placement, room balance, obstacle decoupling) | [`local-surgery-20261123/report.md`](research/lab-notes/campaigns/local-surgery-20261123/report.md), [`r4-report.md`](research/lab-notes/campaigns/local-surgery-20261123/r4-report.md), [`r5-interiors-learning.md`](research/lab-notes/campaigns/local-surgery-20261123/r5-interiors-learning.md) |
| Hierarchical container & room cut (`e3dbal`) | [`e3-c18-cuts.md`](research/lab-notes/campaigns/hunt-tiles-20261122/e3-c18-cuts.md) and [`e3-worlds.md`](research/lab-notes/campaigns/hunt-tiles-20261122/e3-worlds.md) |
| Embedding Push (negative/mixed result, not promoted) | [`ep-report.md`](research/lab-notes/campaigns/embedding-push-20261126/ep-report.md) |
| Equivalence table, 21.3 s replay | [`recipe_canonical_20261127/`](research/campaigns/2026-11_recipe/recipe_canonical_20261127/), run 2026-11-27 |

## Licence

Licensed under the MIT License ([`LICENSE`](LICENSE)). The BSD licence under `basemap/legacy/pumap/`
applies to that nested upstream-derived package.
