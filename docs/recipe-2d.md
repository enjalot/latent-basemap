# The recipe in 2D (and 3D): commands and caveats (Recipe v2)

The recipe builds, scores, queries, and incrementally updates 2D and 3D maps with no campaign code.
The CLI below reflects **Recipe v2** (`FROZEN_RECIPE_V2_SHA256 = 860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831`).
One PyPI environment installed via `pip install -e ".[recipe]"` (providing `numpy`, `torch`, `scipy`,
`scikit-learn`, `threadpoolctl`, `openTSNE>=1.0.4`, `faiss-cpu>=1.16`, and legacy `umap-learn==0.5.12`)
runs every step end-to-end.

## From existing levels (no refit, no search): the 104M acceptance path

```bash
python -m basemap.recipe init   --map OUT --from BUILD --levels 15,18,20 --dim 2 \
    --top15 BUILD/top15-20.i32.npy --cos1 BUILD/cos1-20.f16.npy \
    --parents BUILD/graphs.npz --parent-keys par18_15,par20_18
python -m basemap.recipe top    --map OUT --dreams               # default (2D FFT / 3D Barnes-Hut); or --umap / --positions
python -m basemap.recipe chain  --map OUT --device cpu           # uses OUT/parents.npz
python -m basemap.recipe rows   --map OUT --threads 20 --vectors PART [PART ...]
python -m basemap.recipe rooms  --map OUT --target-room-size 50000 --device cuda
python -m basemap.recipe client --map OUT --out OUT/client       # pq64-d50 inductive OOS index
python -m basemap.recipe query  --client OUT/client --vectors NEW.npy --out NEW_POS.npy
```

- `init` links `BUILD/levels/<name>/centroids.npy` as `OUT/levels/<k>/centroids.npy` (`--copy` copies),
  links `top15`, converts `cos1` to float32, stores the parent lists (`[:, :15]`) in `OUT/parents.npz`, and writes
  `recipe.json` (`map_dim: 2` or `3`, sources).
- `top --dreams` (the Recipe v2 default when no `--umap` / `--model` / `--positions` flag is given) runs
  `DREAMS-openTSNE` (`perplexity=30.0`, `lam=0.03`, PCA-initialized Student-$t$ with detached-scale PCA tether;
  FFT in 2D, Barnes-Hut octree in 3D).
- `rows` skips the search when `OUT/top15.i32.npy` exists (`--search` forces it). The vectors must be given in the
  row order of `top15`. A part is `file.npy`, `a.npy,b.npy` (one array) or `store@index.npy` (row i = store row
  index[i]).
- Outputs: `OUT/top.npy (32768, dim)`, `OUT/world.npz` (`l32768`, `l262144`, `l1048576`, `W`), `OUT/layer.f32.npy (n, dim)`,
  `OUT/rooms.npz`. Positions are unscaled; any downstream scaling (e.g., hexmap scaling by median room radius) is
  applied by the caller.

## From vectors

```bash
python -m basemap.recipe center --map M --vectors X.npy      # optional, narrow-cone encoders (cone score > 0.3 warns)
python -m basemap.recipe levels --map M --vectors X.npy --sizes 32768,262144,1048576 --dim 2
python -m basemap.recipe top    --map M --dreams             # default; --umap kept for v1 reproducibility
python -m basemap.recipe chain  --map M
python -m basemap.recipe rows   --map M --vectors X.npy
python -m basemap.recipe score  --map M --vectors X.npy      # 4,096 queries, exact top 0.1%, B@k, T(k)/C(k), Shepard rho
python -m basemap.recipe rooms  --map M                      # rooms.npz, needed by update
python -m basemap.recipe client --map M --out M/client       # lightweight PQ64 client index for inductive OOS queries
python -m basemap.recipe update --map M --vectors NEW.npy --out M2      # M is not modified; locked Recipe v2 settings
```

`update` in 2D and 3D uses the locked **Recipe v2** settings (`FROZEN_RECIPE_V2_SHA256 = 860da7b0...`):
- Scale-invariant outskirts (radii and clearances normalized to base map scale `r_unit` so 2D and 3D work identically
  without rescaling).
- Per-component mutual-5NN + hubness-aware routing (cleanly separating familiar, interior near-novel, and multiple
  distinct coastal islands in a single mixed batch, and catching hub-collapsing arrivals like `Quick, Draw!`).
- Overloaded existing-cell child splitting (`overload_factor=2.0`), preventing pile-ups (cutting NIH chest X-ray peak
  cell occupancy from `41,603` to `20,689 << 65,535` on the 106M map).
- Bitwise-deterministic GPU spherical k-means (`max_abs_diff = 0.0` across repeated GPU replays).
- 100.0% SHA-256 bitwise immutability on all existing base coordinates.

## Recipe v2 103.65M → 106.03M Verification (`Stage S5.3`, 2026-11-30)

Full end-to-end CLI confirmation (`init -> top --dreams -> chain -> rows -> rooms -> client -> query -> 8 sequential world104 updates -> score`) on MONET `103,649,675` base rows + `2,379,021` rows across 8 external collections (`bl`, `gz2`, `nct_crc`, `nih_cxr`, `prelinger`, `quickdraw`, `rxrx1`, `rxrx3`):

| Dim | `top --dreams` (s) | Base In `w@400` / `w@10k` / `B@15` | OOS `pq64-d50` `w@400` / `w@10k` / `B@15` | 100K `query` (s) | Max Cell Occ (Base → Final) | 103.65M Base Unmoved |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **3D** | 46.7 | 93.46 / **73.75** / 10.57 | 93.92 / **74.99** / 9.91 | 95.5 | 869 → **20,689** | **100.0%** (SHA-256 eq) |
| **2D** | 45.7 | 93.42 / **71.59** / 9.63 | 93.69 / **72.56** / 8.93 | 98.3 | 869 → **20,689** | **100.0%** (SHA-256 eq) |

- Compared with legacy v1 103.65M builds (`N6` 3-hour GPU 3D `wide@10k = 68.58`, Shepard $\rho = 0.097$; `U05` 2D `wide@10k = 60.15`, Shepard $\rho = 0.119$), `DREAMS-openTSNE` gains **`+5.17 pt` in 3D** and **`+11.44 pt` in 2D** at `wide@10k` (and `3.18×` higher Shepard $\rho$ in Stage S2.3: `0.307` 3D / `0.290` 2D) in under a minute on CPU.
- `rooms` at 1,048,576 centroids uses GPU `space_rooms` and `MiniBatchKMeans` micro-cells (`len(live) > 300_000`), completing in `180 s` (3D) / `202 s` (2D).
- Unit & promotion suite (`PYTHONPATH=. pytest -q tests/`): **32 passed** (`test_recipe_smoke.py`, `test_recipe_2d.py`, `test_recipe_v2_metrology.py`, `test_recipe_v2_s3.py`, `test_recipe_v2_promotion.py`), covering bitwise GPU determinism (`max_diff == 0.0`), 2D/3D scale invariance ($s \in \{0.01, 1, 100\}$), `DREAMS-openTSNE`, `client`/`query`, and standalone `train_top`.

## Caveats

- Legacy `--umap` reproducibility still requires pinned `umap-learn==0.5.12` and `pynndescent==0.6.0` (both remain in the `recipe` extra). For new builds, prefer the default `--dreams` (`openTSNE>=1.0.4`).
- `rows` at 104M takes ~35–40 min on 20 CPU processes using `fork` (Linux); pass `--threads 1` on non-fork platforms or after CUDA initialization.
- `update` holds one arriving collection in memory and the finest centroid table (3.2 GB at $2^{20}$) on the device.
- Package isolation: `basemap/recipe/` contains zero machine paths or campaign imports (`grep -rn "/data\|/home" basemap/recipe` is empty).
- Licensed under the MIT License ([`LICENSE`](../LICENSE)).
