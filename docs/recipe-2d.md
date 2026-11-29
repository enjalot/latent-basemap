# READY: 2D maps from `basemap.recipe` (branch `recipe-2d-20261129`)

The recipe builds and updates 2D maps with no campaign code. The CLI below is stable from this commit on.
Interpreter used for every check: one with numpy, torch, scipy, scikit-learn, threadpoolctl, umap-learn 0.5.12
(`pip install -e ".[recipe]"`, or `PYTHONPATH=<this worktree>`). The `levels` step's faiss.contrib.e_means comes with
`faiss-cpu` 1.16 from PyPI (in the `recipe` extra): one PyPI environment runs every step (checked in a clean uv venv,
2026-11-29: levels plus all 15 tests in 20 s).

## From existing levels (no refit, no search): the 104M acceptance path

```bash
python -m basemap.recipe init --map OUT --from BUILD --levels 15,18,20 --dim 2 \
    --top15 BUILD/top15-20.i32.npy --cos1 BUILD/cos1-20.f16.npy \
    --parents BUILD/graphs.npz --parent-keys par18_15,par20_18
python -m basemap.recipe top   --map OUT --umap                 # or --positions saved_top.npy  (k, 2)
python -m basemap.recipe chain --map OUT --device cpu           # uses OUT/parents.npz
python -m basemap.recipe rows  --map OUT --threads 20 --vectors PART [PART ...]
```

- `init` links `BUILD/levels/<name>/centroids.npy` as `OUT/levels/<k>/centroids.npy` (`--copy` copies),
  links `top15`, converts `cos1` to float32, stores the parent lists (`[:, :15]`) in `OUT/parents.npz`, writes
  `recipe.json` (`map_dim: 2`, sources).
- `rows` skips the search when `OUT/top15.i32.npy` exists (`--search` forces it). The vectors must be given in the
  row order of `top15`. A part is `file.npy`, `a.npy,b.npy` (one array) or `store@index.npy` (row i = store row
  index[i]). The 104M build's storage order is three parts:
  `"$R/f/q3/monet-ref19m.f16.npy,$R/h/h2/ref-tail.f16.npy@$N/seg-a-rolepos.npy"`,
  `"$R/m/hunt-monet/pca768.f16.npy@$N/seg-b-m1pos.npy"`,
  `"<segment C file>@$N/seg-c-filepos.npy"` (segment C was deleted from the build; regenerate it with
  latent-hunt-lab `pipeline/world104/vectors.py regen`, digest-checked, ~6 min).
  The full runner used for the check is `gsv:/data2/hunt-lab/hexmap/recipe2d-check/run.sh`.
- Outputs: `OUT/top.npy (32768, 2)`, `OUT/world.npz` (`l32768`, `l262144`, `l1048576`, `W`), `OUT/layer.f32.npy
  (n, 2)`. Positions are in raw UMAP units: the campaign's map (`monet104-leaf-base`) is these times one factor
  (`scale_to_3d_room_radius` 9.802085798362638, from its rooms; float32 multiply for rows).

## From vectors

```bash
python -m basemap.recipe center --map M --vectors X.npy      # optional, narrow-cone encoders (cone score > 0.3 warns)
python -m basemap.recipe levels --map M --vectors X.npy --sizes 32768,262144,1048576 --dim 2
python -m basemap.recipe top    --map M --umap
python -m basemap.recipe chain  --map M
python -m basemap.recipe rows   --map M --vectors X.npy
python -m basemap.recipe score  --map M --vectors X.npy      # 4,096 queries, exact top 0.1%
python -m basemap.recipe rooms  --map M                      # rooms.npz, needed by update
python -m basemap.recipe update --map M --vectors NEW.npy --out M2      # M is not modified
```

`update` in 2D: far-novel collections become islands on a ring outside the map (`outskirt_islands.{json,npz}`),
related ones dock beside an earlier island, familiar ones dock inside by rule 1c; base rows byte-identical.
Settings: the built-in frozen round 6 copy (`--settings file` is checked against it). Display rooms of the new
material use the frozen balance (~3,000 to 23,000 rows).

## Checks

- `PYTHONPATH=. python -m pytest -q tests/test_recipe_2d.py tests/test_recipe_smoke.py` — 15 passed, ~20 s on an idle CPU
  (62 s while a 20-process job ran beside it).
- 3D unchanged: `tests/regression/regress3d.py` against `main` at `db4f3f8`: 74 of 74 arrays byte-identical
  (top, chain, rows, score, rooms, update, score after update); `recipe.json` adds only `map_dim`.
- 104M acceptance (2026-11-29, seed 0, the campaign's environment, CPU): from the build's levels, top15, cos1 and
  parent lists, `top --umap` + `chain` + `rows` reproduce the campaign's 2D positions **byte for byte**: the 32,768
  top positions, all 262,144 and 1,048,576 chained positions (max difference 0.0), and all 103,649,675 row
  positions (0 rows differ after the campaign's single float32 scale; max difference 0.0). Times: top 56 s, chain
  299 s, rows 2,629 s on 20 processes (no search). Outputs `gsv:/data2/hunt-lab/hexmap/recipe2d-check/map104-2d/`.
- The regenerated segment C vectors used for the check were deleted on 2026-11-29 (regenerate with latent-hunt-lab
  `pipeline/world104/vectors.py regen`, ~6 min, digest-checked).

## The generic pipeline's runs (reported by the pipeline agent, 2026-11-29)

- Its rebuild of the 104M map through this CLI matched the campaign build cell for cell.
- Its `update` run at real scale differed from the campaign in small ways: new clusters per collection off by 1 or
  2, a handful of joined rows. That is expected from the code, for two reasons: (1) the campaign (latent-hunt-lab
  `pipeline/world104/surgery.py`) balanced each collection's new rooms once, after the whole sequence, with the
  end-of-sequence centroid masses (later arrivals add rows to earlier new centroids); `update` balances each
  arrival's new rooms when it arrives, with the masses at that moment (same seeds, `seed*1000 + step*17`), so
  dwarf / giant decisions near the thresholds can flip; (2) the candidate and anchor k-means run on CUDA with float32
  `index_add_`, which is not bit-reproducible across runs (round 5 measured 14 of 1,961 centroids differing), so a
  few rows near a tie between an old and a new centroid change side. Base rows and cells are unaffected in both.

## Caveats

- A seeded UMAP top is repeatable only with the same umap-learn / pynndescent / numba versions (pinned in the
  `recipe` extra: umap-learn 0.5.12, pynndescent 0.6.0). If the environment differs, give the saved layout:
  `top --positions gsv:/data2/hunt-lab/hexmap/world104/work/base/w15_raw.npy` (the campaign's raw top).
- `rows` at 104M takes ~40 min on 20 processes; it forks (Linux).
- The map is unscaled. Any later scaling (the hexmap pipeline scales by the median room radius) is the
  caller's.
- `update` holds one arriving collection in memory and the finest centroid table (3.2 GB at 2^20) on the device.
- Docstrings still name the MONET campaigns and lab-note files as provenance; no path, dataset name or
  constant of theirs is in code (`grep -rn "/data\|/home\|enjalot" basemap/recipe` is empty).
- The repository has no licence file.
