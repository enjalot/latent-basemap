# 2026-05-09 — latent-basemap local experiment setup on GSV

**Machine:** GSV
**Repo:** `gsv:/home/enjalot/code/latent-basemap`
**Goal:** Move latent-basemap from mostly Modal-run experiments to disciplined
local experimentation with manifests, local asset inventory, and reproducible
small baselines before longer RTX 5090 runs.

## Progress

### Experiment bookkeeping PR

Created and pushed `latent-basemap` branch
`codex/local-experiment-bookkeeping`, commit `b17ff24`, draft PR #4.

The PR adds:
- H5 data source support for existing configs.
- Per-run `manifest.json` plus embedded `run_manifest` in `results.json`.
- Effective config, git state, host/device metadata, data asset manifests.
- Explicit eval contract labels: `holdout_rows` vs
  `transductive_full_graph`.
- `experiments/inventory_assets.py` for local and Modal asset inventories.
- `docs/LOCAL_EXPERIMENTS.md` with GSV setup notes.

Validation before push:
- `python3 -m py_compile experiments/experiment_config.py experiments/run_experiment.py experiments/compare_results.py experiments/inventory_assets.py`
- `python3 -m experiments.run_experiment experiments/configs/ls_squad_20k.yaml --dry-run`
- `python3 -m experiments.inventory_assets --local /data/checkpoints/pumap --output /tmp/lb_assets_smoke.json`

### Local assets

Initial inventory:
- Local `/data/checkpoints/pumap`: `edges_150m_k15.npz`,
  `faiss_ivf_pq_150m.index`.
- Local `/data/embeddings`: 406 inventoried files, about 465 GB.
- Modal `pumap-data:/precomputed`: LS-SQuAD `nn15`, `nn50`, `nn100`
  `P_sym` and negative-edge pickles.
- Modal `checkpoints:/pumap`: 3M, 15M, 30M, 150M edges/indices and prior
  model checkpoints.

Pulled small LS-SQuAD assets from `pumap-data` to:
- `gsv:/data/latent-basemap/ls-squad/embedding-003.h5` (124 MB)
- `gsv:/data/latent-basemap/ls-squad/umap-001.parquet` (243 KB)
- `gsv:/data/latent-basemap/precomputed/ls-squad_nn100_psym.pkl` (22 MB)
- `gsv:/data/latent-basemap/precomputed/ls-squad_nn100_negatives.pkl` (105 MB)

### Environment

Created `.venv` with `uv` and installed repo requirements.

Issue found: the default install selected `torch 2.11.0+cu130`. The RTX 5090
host currently has driver/CUDA 12.8 (`nvidia-smi` driver 570.211.01), so PyTorch
reported:

```text
CUDA initialization: The NVIDIA driver on your system is too old (found version 12080)
torch 2.11.0+cu130
cuda_available False
```

Next action: replace the torch wheel with a CUDA 12.8-compatible build before
running GPU experiments.

Reinstalled torch from the PyTorch CUDA 12.8 index with `uv`:

```text
torch 2.11.0+cu128
torch_cuda 12.8
cuda_available True
device NVIDIA GeForce RTX 5090
```

Tiny CUDA matmul succeeded.

### Smoke experiment

Ran:

```bash
python3 -m experiments.run_experiment experiments/configs/smoke_test.yaml \
  --override train.device=cuda logging.save_model=false logging.save_embeddings=false
```

First attempt exposed a local CUDA-path bug in `ParametricUMAP.fit()`:
`torch.nn.BCELoss` is unsafe under autocast. Patched
`basemap/pumap/parametric_umap/core.py` to keep the model forward under
autocast but compute BCE in fp32.

Second attempt passed:

```text
trustworthiness: 0.9613
distance_correlation: 0.5090
knn_preservation: 0.8460
silhouette: 0.7837
train_time: 2.0s
```

Result dir:
`gsv:/home/enjalot/code/latent-basemap/experiments/results/smoke_test_20260509_042512_5b839570`

### Autoresearch baseline reproduction

Ran the current `autoresearch/train.py` on CUDA using the pulled LS-SQuAD data,
writing logs to:

`gsv:/home/enjalot/code/latent-basemap/experiments/results/autoresearch_repro_20260509_042549`

Result:

```text
knn_10: 0.278006
knn_25: 0.303607
knn_50: 0.317424
trustworthiness: 0.893852
dist_corr: 0.470880
ref_procrustes: 0.518568
ref_knn_overlap: 0.271112
training_seconds: 180.0
eval_seconds: 1.3
num_epochs: 12
num_steps: 51969
```

This reproduces and slightly improves the previous local `autoresearch/run.log`
(`knn_10: 0.271970`) under the same 180s training budget. The old
`program.md` claim that KNN is stuck at 5-9% is stale.

### Unified runner LS-SQuAD baseline

Added local configs for manifest-backed LS-SQuAD experiments:
- `experiments/configs/local_ls_squad_20k.yaml`
- `experiments/configs/local_ls_squad_nn100_precomputed.yaml`

Ran a 3-epoch CUDA check through the unified experiment runner using the
precomputed `nn100` graph:

```text
trustworthiness: 0.7352
distance_correlation: 0.4219
knn_preservation: 0.0419
train_time: 52.9s
```

Result dir:
`gsv:/home/enjalot/code/latent-basemap/experiments/results/local_ls_squad_nn100_precomputed_20260509_042928_93f22836`

Interpretation: this run is deliberately not comparable to the autoresearch
baseline yet. It exercises the cleaner manifest/config path, but uses the stock
`ParametricUMAP` MLP and loss rather than the custom autoresearch architecture
and tuning. The low KNN score is therefore a useful regression target for
bringing the successful autoresearch recipe into the disciplined runner.

### Follow-up infra fixes before sweeps

Found and patched two experiment-control issues:
- CLI boolean overrides used Python's `bool("false")` behavior, so flags like
  `logging.save_model=false` could silently become `true`.
- `ParametricUMAP.fit()` always emitted tqdm progress bars, which made captured
  sweep logs very large. Added `train.verbose` and wired it through the runner.

Validation:

```bash
python3 -m py_compile experiments/experiment_config.py \
  experiments/run_experiment.py basemap/pumap/parametric_umap/core.py

python3 -m experiments.run_experiment experiments/configs/smoke_test.yaml \
  --dry-run \
  --override logging.save_model=false logging.save_embeddings=false train.verbose=false
```

The dry-run now shows all three overridden booleans as `false`.

## Open

- Commit and push the CUDA/BCE fix, override parsing fix, verbosity control, and
  local LS-SQuAD configs.
- Run a holdout-row LS-SQuAD baseline through the unified runner.
- Port the successful autoresearch architecture/loss settings into a
  manifest-backed runner path.

### Manifest-backed autoresearch recipe

Ported the current best `autoresearch/train.py` recipe into the unified runner:
- residual bottleneck architecture
- `a=0.5`, `b=0.4`
- `pos_ratio=0.2`, batch size 3072
- log-distance correlation loss with `correlation_weight=150`
- warmup + cosine LR schedule

Ran:

```bash
python3 -m experiments.run_experiment \
  experiments/configs/local_ls_squad_autoresearch_recipe.yaml \
  --override train.device=cuda logging.save_model=false logging.save_embeddings=false
```

Result:

```text
trustworthiness: 0.8929
distance_correlation: 0.4652
knn_preservation: 0.2732
train_time: 234.1s
```

Result dir:
`gsv:/home/enjalot/code/latent-basemap/experiments/results/local_ls_squad_autoresearch_recipe_20260509_043742_90d49fd7`

This nearly matches the standalone autoresearch baseline
(`knn_10=0.278006`, `trustworthiness=0.893852`) while adding the new run
manifest/effective-config bookkeeping. The remaining differences are likely
runner mechanics: unified runner used AMP by default and epoch-count training,
while `autoresearch/train.py` uses full precision and a wall-clock budget.

Added a `train.use_amp` config knob so the next run can test exact full-precision
behavior without editing code.

Full-precision comparison:

```bash
python3 -m experiments.run_experiment \
  experiments/configs/local_ls_squad_autoresearch_recipe.yaml \
  --override train.device=cuda train.use_amp=false \
  logging.save_model=false logging.save_embeddings=false
```

Result:

```text
trustworthiness: 0.8945
distance_correlation: 0.4719
knn_preservation: 0.2709
train_time: 260.6s
```

Result dir:
`gsv:/home/enjalot/code/latent-basemap/experiments/results/local_ls_squad_autoresearch_recipe_20260509_044248_3c5b7149`

Interpretation: full precision slightly improves trustworthiness and distance
correlation but does not close the KNN gap. AMP is acceptable for sweeps unless
future runs show instability.

Short epoch-budget bracket with AMP:

| epochs | trustworthiness | dist corr | knn | train time |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.8706 | 0.4674 | 0.1985 | 25.7s |
| 2 | 0.8920 | 0.4698 | 0.2675 | 43.6s |
| 3 | 0.9017 | 0.4483 | 0.2857 | 63.9s |
| 4 | 0.8941 | 0.4621 | 0.2807 | 82.1s |

The 3-epoch budget currently looks best on KNN and is faster than the old
180-second autoresearch loop. This suggests the previous recipe was likely
training beyond the useful part of its cosine schedule.

Found another bookkeeping gap: the unified runner was not seeding torch and was
not passing `data.random_seed` into the trainer. Patched and pushed
`6ac1164 Seed local experiment runs` before seed-replicate experiments.

Seeded 3-epoch replicates:

| seed | trustworthiness | dist corr | knn | train time |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.8939 | 0.4664 | 0.2742 | 63.5s |
| 43 | 0.8956 | 0.4667 | 0.2794 | 63.7s |
| 44 | 0.8920 | 0.4710 | 0.2709 | 63.6s |

Mean `knn_preservation=0.2748`, stdev `0.0043`. The earlier unseeded
`knn=0.2857` should be treated as a lucky initialization, not the expected
3-epoch result.

Schedule and loss-weight sweep:

| setting | seed | trustworthiness | dist corr | knn | train time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3ep, steps=15000, cw=150 | 42 | 0.8990 | 0.4640 | 0.2879 | 63.2s |
| 3ep, steps=18000, cw=150 | 42 | 0.9013 | 0.4636 | 0.2939 | 63.8s |
| 3ep, steps=18000, cw=150 | 43 | 0.8993 | 0.4642 | 0.2899 | 63.5s |
| 3ep, steps=18000, cw=150 | 44 | 0.8989 | 0.4651 | 0.2845 | 63.8s |
| 3ep, steps=20000, cw=150 | 42 | 0.8988 | 0.4638 | 0.2909 | 62.3s |
| 3ep, steps=24000, cw=150 | 42 | 0.8956 | 0.4651 | 0.2719 | 62.7s |
| 3ep, steps=18000, cw=200 | 42 | 0.9035 | 0.4613 | 0.2940 | 63.7s |
| 3ep, steps=18000, cw=200 | 43 | 0.8980 | 0.4643 | 0.2893 | 63.8s |
| 3ep, steps=18000, cw=200 | 44 | 0.8975 | 0.4681 | 0.2882 | 63.4s |
| 3ep, steps=18000, cw=300 | 42 | 0.9012 | 0.4631 | 0.2994 | 63.7s |
| 3ep, steps=18000, cw=300 | 43 | 0.8981 | 0.4644 | 0.2885 | 63.6s |
| 3ep, steps=18000, cw=300 | 44 | 0.8981 | 0.4696 | 0.2845 | 63.6s |
| 3ep, steps=18000, cw=500 | 42 | 0.8999 | 0.4709 | 0.2905 | 64.0s |

The `steps=18000`, `correlation_weight=200` setting is the current default
candidate: slightly lower peak than `cw=300`, but less seed variance.

Position-ratio probes at `steps=18000`, `cw=150`, seed 42:

| pos_ratio | trustworthiness | dist corr | knn | train time |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.9100 | 0.5003 | 0.2766 | 118.3s |
| 0.15 | 0.9111 | 0.4831 | 0.2932 | 78.3s |
| 0.20 | 0.9013 | 0.4636 | 0.2939 | 63.8s |
| 0.25 | 0.8786 | 0.4533 | 0.2628 | 52.6s |

Lower `pos_ratio` improves trustworthiness/correlation but costs wall time and
does not beat the KNN of `0.20` in this small probe.

Updated `local_ls_squad_autoresearch_recipe.yaml` to the cleaner default:
3 epochs, cosine horizon 18k, `correlation_weight=200`, AMP on. Also patched
the AMP scheduler interaction so future runs do not emit the repeated scheduler
warning. Validation after the warning fix produced `knn=0.2897`,
`trustworthiness=0.8981`, `distance_correlation=0.4598`.

### Holdout-row generalization check

Ran the tuned recipe through the non-precomputed H5 config so the runner used
an 80/20 train/test split and recomputed the `nn100` graph on train rows.

Graph prep for 16,766 train rows was cheap locally:
- FAISS `nn100` search + UMAP probabilities: about 6.4s.
- Negative sampling + shuffle: about 7s.

Results:

| setting | split | trustworthiness | dist corr | knn | train time |
| --- | --- | ---: | ---: | ---: | ---: |
| 3ep holdout | train | 0.8905 | 0.4616 | 0.2636 | 64.1s |
| 3ep holdout | test | 0.8681 | 0.4789 | 0.1980 | 64.1s |
| 6ep holdout | train | 0.8948 | 0.4613 | 0.2890 | 110.1s |
| 6ep holdout | test | 0.8720 | 0.4747 | 0.2194 | 110.1s |
| 12ep holdout | train | 0.9018 | 0.4650 | 0.3156 | 198.1s |
| 12ep holdout | test | 0.8729 | 0.4766 | 0.2282 | 198.1s |

Interpretation: held-out `transform()` quality is far below transductive
full-graph quality. More epochs helped but did not close the gap. This should
be a first-class research axis, because the map-quality story depends on
whether we care about fitting a fixed corpus transductively or projecting new
points into an existing map.

Added `experiments/configs/local_ls_squad_holdout_recipe.yaml` for this
reproducible holdout track.

## Autonomous run block — 8 hour local plan

Started after the bookkeeping PR was merged to `main` and pulled locally.

Research target: disciplined LS-SQuAD experiments that inform the ultimate goal
of training a very large parametric projector over an embedding space. The
primary metric for this block is held-out projection quality, not just
transductive fixed-corpus map quality.

Run order:
1. Seeded LS-SQuAD holdout baseline replicates.
2. Holdout epoch-budget sweep.
3. Capacity/regularization and loss/sampling sweeps based on the budget result.
4. Transductive sanity checks for the best holdout candidates.
5. Scale-readiness inventory/pilot for the next local step.

### 12-epoch holdout baseline replicates

Config: `experiments/configs/local_ls_squad_holdout_recipe.yaml`.

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.3156 | 0.2282 | 0.8729 | 0.4766 | 196.2s |
| 43 | 0.3125 | 0.2383 | 0.8788 | 0.4691 | 197.0s |
| 44 | 0.3153 | 0.2264 | 0.8749 | 0.4527 | 198.8s |

Mean test KNN: `0.2310`, stdev `0.0064`.

Interpretation: the holdout gap is stable, not a one-seed accident. The model
learns the training graph to about `0.31` KNN but projects held-out rows at only
about `0.23` KNN under the current recipe.

### Holdout budget sweep

Seed 42 with cosine horizon scaled to the epoch budget:

| epochs | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.3156 | 0.2282 | 0.8729 | 0.4766 | 196.2s |
| 18 | 0.3260 | 0.2365 | 0.8762 | 0.4719 | 289.3s |
| 24 | 0.3291 | 0.2353 | 0.8776 | 0.4700 | 381.8s |

Interpretation: more training helps from 12 to 18 epochs but appears to plateau
by 24 epochs. The training KNN continues to rise, while held-out KNN barely
moves. Current next step: replicate 18 epochs across seeds, then treat
architecture/loss/sampling as higher leverage than simply training longer.

18-epoch replicates:

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.3260 | 0.2365 | 0.8762 | 0.4719 | 289.3s |
| 43 | 0.3216 | 0.2409 | 0.8800 | 0.4663 | 290.2s |
| 44 | 0.3214 | 0.2340 | 0.8753 | 0.4526 | 292.4s |

Mean test KNN: `0.2371`, stdev `0.0035`. This is a small but stable improvement
over the 12-epoch mean `0.2310`. It is not enough by itself to solve inductive
projection.

### Holdout capacity sweep

Seed 42, 18 epochs, cosine horizon 108k:

| hidden | layers | params | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 3 | 1,084,546 | 0.3260 | 0.2365 | 0.8762 | 0.4719 | 289.3s |
| 384 | 3 | 684,386 | 0.3226 | 0.2307 | 0.8674 | 0.4649 | 290.5s |
| 768 | 3 | 2,142,914 | 0.3348 | 0.2435 | 0.8774 | 0.4708 | 298.8s |
| 512 | 2 | 936,706 | 0.3303 | 0.2320 | 0.8720 | 0.4760 | 273.1s |
| 512 | 4 | 1,232,386 | 0.3291 | 0.2366 | 0.8802 | 0.4706 | 299.7s |

Interpretation: width helps more than depth in this small sweep. The 768x3
projector improved held-out KNN to `0.2435` on seed 42 with only modest runtime
cost. Next action: replicate 768x3 across seeds 43/44 before treating it as a
real gain.

768x3 replicates:

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.3348 | 0.2435 | 0.8774 | 0.4708 | 298.8s |
| 43 | 0.3340 | 0.2593 | 0.8857 | 0.4508 | 299.1s |
| 44 | 0.3270 | 0.2457 | 0.8760 | 0.4490 | 299.5s |

Mean test KNN: `0.2495`, stdev `0.0085`. This is the strongest holdout result
so far and supports the large-projector intuition: more capacity helps the
parametric transform learn structure that transfers to unseen points.

### Holdout loss/sampling sweep on 768x3

Seed 42, 18 epochs, hidden 768, 3 layers:

| correlation weight | pos ratio | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 0.20 | 0.3348 | 0.2435 | 0.8774 | 0.4708 | 298.8s |
| 100 | 0.20 | 0.3369 | 0.2445 | 0.8804 | 0.4633 | 300.9s |
| 300 | 0.20 | 0.3293 | 0.2409 | 0.8792 | 0.4731 | 298.4s |
| 200 | 0.15 | 0.3582 | 0.2518 | 0.8829 | 0.4743 | 385.8s |
| 200 | 0.25 | 0.3064 | 0.2265 | 0.8623 | 0.4607 | 250.3s |

Interpretation: lower positive ratio (`0.15`) improves both train and held-out
KNN, and also improves trustworthiness/correlation, at a meaningful runtime
cost. Higher positive ratio (`0.25`) is bad. Correlation weight changes are
minor compared with sampling and width. Next action: replicate the 768x3,
`pos_ratio=0.15` setting across seeds.

768x3, `pos_ratio=0.15` replicates:

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.3582 | 0.2518 | 0.8829 | 0.4743 | 385.8s |
| 43 | 0.3559 | 0.2649 | 0.8899 | 0.4615 | 384.1s |
| 44 | 0.3479 | 0.2560 | 0.8849 | 0.4612 | 385.4s |

Mean test KNN: `0.2576`, stdev `0.0067`. Mean test trustworthiness:
`0.8859`, stdev `0.0036`. This is the best LS-SQuAD holdout-row result so far.
The current lesson is that the inductive projector benefits from both more
width and more negative pressure. The cost is runtime: this setting is about
`1.29x` slower than 768x3 with `pos_ratio=0.20`.

### Width continuation probe

Seed 42, 18 epochs, `pos_ratio=0.15`, hidden 1024, 3 layers:
`train_knn=0.3731`, `test_knn=0.2622`, `test_trust=0.8860`,
`test_dist_corr=0.4780`, `train_time=404.7s`, params `3,545,346`.

Interpretation: width is still buying held-out structure on seed 42. The gain
over 768x3 seed 42 (`0.2518`) is large enough to replicate despite the runtime
cost. Next action: run seeds 43/44 for 1024x3, `pos_ratio=0.15`.

1024x3, `pos_ratio=0.15` replicates:

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.3595 | 0.2622 | 0.8860 | 0.4780 | 404.7s |
| 43 | 0.3557 | 0.2672 | 0.8906 | 0.4693 | 405.6s |
| 44 | 0.3504 | 0.2629 | 0.8880 | 0.4597 | 403.0s |

Mean test KNN: `0.2641`, stdev `0.0027`. Mean test trustworthiness:
`0.8882`, stdev `0.0023`. This improves over the 768x3, `pos_ratio=0.15`
family (`0.2576 +/- 0.0067`) and is now the best LS-SQuAD holdout-row recipe.
The improvement is modest but stable enough to keep capacity as a primary axis
for future scale experiments.

### Transductive sanity check for best holdout recipe

Full LS-SQuAD precomputed graph, 3 epochs, hidden 1024, 3 layers,
`pos_ratio=0.15`:

| seed | knn | trust | dist corr | train time |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 0.3068 | 0.9149 | 0.4737 | 87.3s |
| 43 | 0.3034 | 0.9147 | 0.4742 | 87.8s |
| 44 | 0.3009 | 0.9118 | 0.4733 | 87.7s |

Mean KNN: `0.3037`, stdev `0.0029`; mean trustworthiness: `0.9138`. This
passes the sanity check: the architecture/sampling settings that improve
held-out rows also improve the transductive LS-SQuAD benchmark relative to the
earlier 512x3 recipe.

### Scale-readiness inventory and 100k pilot

Local inventory outputs:

- `experiments/results/asset_inventory_20260509_174937.json`
- `experiments/results/modal_inventory_20260509_174957.json`

Local assets found:

- `/data/checkpoints/pumap/edges_150m_k15.npz` (`7.41GB`)
- `/data/checkpoints/pumap/faiss_ivf_pq_150m.index` (`8.41GB`)
- `/data/latent-basemap/ls-squad` and precomputed LS-SQuAD graph assets
- `/data/embeddings` with `406` interesting files totaling about `465GB`

Modal volumes still visible: `pumap-data`, `checkpoints`, `embeddings`, plus
older data/cache volumes. The current local machine already has the 150M
edge/index pair, but the unified runner intentionally refuses
`data.precomputed_edges_path` until an edge-list trainer is wired in. That is
the main blocker for using the 150M graph directly.

Code fixes made during scale setup:

- `MemmapArrayConcatenator` now uses `np.load(..., mmap_mode="r")` so standard
  `.npy` headers and float16 dtypes are respected.
- Memmap sampling now gathers requested rows before materializing all shards,
  which allowed a `100k` random sample from a `390,852,269` row local embedding
  family.
- BCE inputs/targets are clamped after non-finite cleanup, and training now
  aborts after 100 consecutive non-finite losses instead of producing a long
  misleading run.

100k pilot dataset:
`/data/embeddings/pile-uncopyrighted-chunked-500-mxbai-edge-32m/train`,
sampled to `100,000` rows, `64` dimensions, with an `80k/20k` holdout split.
Graph prep was cheap: 100k sample load about `12.7s`, 80k FAISS k=15 graph
about `14s`, negative sampling/shuffle about `6s`.

Parametric pilot results:

| n | a | b | corr weight | pos ratio | epochs | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100k | 0.5 | 0.4 | 200.0 | 0.15 | 3 | 0.0275 | 0.0256 | 0.5912 | 0.8708 | 55.8s |
| 100k | 1.0 | 1.0 | 0.1 | 0.20 | 3 | 0.0230 | 0.0210 | 0.5754 | 0.8705 | 57.0s |
| 100k | 1.0 | 1.0 | 0.0 | 0.50 | 10 | 0.0291 | 0.0278 | 0.5850 | 0.7978 | 82.0s |
| 50k | 1.0 | 1.0 | 0.0 | 0.50 | 3 | 0.0243 | 0.0230 | 0.5794 | 0.8398 | 17.7s |
| 50k | 0.5 | 0.4 | 0.0 | 0.50 | 10 | 0.0258 | 0.0248 | 0.5786 | 0.8408 | 37.4s |

After installing `umap-learn` with `uv pip`, the 50k run produced a standard
UMAP reference on the same split: test KNN `0.1332`, trustworthiness `0.6984`,
distance correlation `0.5271`. The parametric runs are therefore not close to
the local-neighborhood target on this 64-d pile sample yet. Train and test KNN
are both low, so this is a fitting/objective issue, not only an inductive
generalization issue.

Current interpretation: LS-SQuAD improvements transfer as process lessons
(capacity, sampling, logging), but the scale pilot needs a local-structure
focused trainer/debug phase before larger samples. The next high-leverage axis
is not more rows; it is closing the 50k parametric-vs-UMAP KNN gap, likely by
inspecting loss weighting/target probabilities and adding better edge-list or
positive-weight handling.

## 2026-05-11 autonomous 50k scale-debug series

Goal: use the dedicated GPU/RAM window to close the 50k parametric-vs-standard
UMAP local-neighborhood gap before spending time on larger row counts.

Initial known reference:

- 50k pile/mxbai sample, standard UMAP test KNN `0.1332`, trust `0.6984`.
- Matching parametric controls were only test KNN `0.023-0.025`.

Planned first block:

1. Confirm the 50k UMAP-only control across seeds.
2. Sweep epoch budget for UMAP-only training.
3. If KNN moves, sweep `pos_ratio`; if it does not, treat objective/edge
   weighting as the likely blocker.

### 50k target semantics and epoch budget

The original 50k UMAP-only controls used `P_sym` probabilities as BCE targets
for positive edges. That appears to be wrong for this objective: most positive
probabilities are small, so BCE can reduce loss while still pushing positive
edges toward low similarity.

Added `train.positive_target_mode` with default `probability` for backwards
compatibility and new option `binary`, which uses target `1.0` for positive
edges and `0.0` for negatives.

Results on the 50k pile/mxbai split:

| mode | seed | epochs | cosine steps | pos ratio | train knn | test knn | test trust | test dist corr | train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| probability | 42 | 3 | 2500 | 0.50 | 0.0243 | 0.0230 | 0.5794 | 0.8398 | 17.7s |
| probability | 43 | 3 | 2500 | 0.50 | 0.0255 | 0.0255 | 0.5796 | 0.8223 | 18.0s |
| probability | 44 | 3 | 2500 | 0.50 | 0.0246 | 0.0243 | 0.5794 | 0.7631 | 18.0s |
| probability | 42 | 10 | 2500 | 0.50 | 0.0261 | 0.0254 | 0.5832 | 0.8406 | 37.9s |
| probability | 42 | 30 | 2500 | 0.50 | 0.0261 | 0.0254 | 0.5832 | 0.8406 | 94.4s |
| probability | 42 | 60 | 2500 | 0.50 | 0.0261 | 0.0254 | 0.5832 | 0.8406 | 180.8s |
| binary | 42 | 3 | 2500 | 0.50 | 0.0402 | 0.0387 | 0.6067 | 0.8613 | 17.7s |
| binary | 42 | 10 | 2500 | 0.50 | 0.0869 | 0.0779 | 0.6461 | 0.8649 | 37.9s |
| binary | 42 | 30 | 2500 | 0.50 | 0.0869 | 0.0779 | 0.6461 | 0.8649 | 95.2s |
| binary | 42 | 30 | 7710 | 0.50 | 0.1482 | 0.1190 | 0.6924 | 0.8765 | 94.6s |
| binary | 42 | 60 | 15420 | 0.50 | 0.1715 | 0.1326 | 0.7056 | 0.8742 | 179.7s |

Interpretation:

- The 50k gap was real across seeds under probability targets.
- Binary positive targets are a major fix: 60 epochs reached test KNN `0.1326`,
  essentially matching the standard UMAP reference KNN `0.1332`, with higher
  trustworthiness (`0.7056` vs `0.6984`).
- The earlier 30/60 epoch flatline was partly a cosine-schedule bookkeeping
  issue: `total_steps_estimate=2500` ended the schedule around 10 epochs.
  Scaled horizons (`epochs * batches_per_epoch`) are needed for fair longer
  budgets.

Next action: sweep `pos_ratio` using binary targets and scaled schedules.

### 50k binary-target positive-ratio sweep

Settings: 50k pile/mxbai sample, seed 42, `a=1.0`, `b=1.0`,
`correlation_weight=0`, `positive_target_mode=binary`, 60 epochs, cosine
horizon scaled to each run's batches per epoch.

| pos ratio | cosine steps | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 38520 | 0.1834 | 0.1443 | 0.7252 | 0.8342 | 332.5s |
| 0.35 | 22020 | 0.1788 | 0.1413 | 0.7164 | 0.8704 | 224.3s |
| 0.50 | 15420 | 0.1715 | 0.1326 | 0.7056 | 0.8742 | 179.7s |
| 0.65 | 11880 | 0.1599 | 0.1263 | 0.6959 | 0.8671 | 154.8s |
| 0.80 | 9660 | 0.1432 | 0.1159 | 0.6806 | 0.8733 | 137.8s |

Interpretation: the best KNN/trust setting is `pos_ratio=0.20`, which beats
the standard UMAP reference on the same 50k split (`knn=0.1332`,
`trust=0.6984`). The tradeoff is lower distance correlation than `pos_ratio`
`0.35-0.80`. Next action: replicate `pos_ratio=0.20` across seeds, then take
it to 100k if stable.

50k best-recipe replicates:

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1834 | 0.1443 | 0.7252 | 0.8342 | 332.5s |
| 43 | 0.1789 | 0.1457 | 0.7239 | 0.8498 | 332.2s |
| 44 | 0.1772 | 0.1437 | 0.7205 | 0.7993 | 335.7s |

Mean test KNN: `0.1446`, stdev `0.0010`; mean trustworthiness: `0.7232`.
This is stable enough to promote to 100k.

### 100k transfer of 50k best recipe

Settings: 100k pile/mxbai sample, seed 42, 80k/20k train/test split, 1024x3
residual bottleneck projector, `a=1.0`, `b=1.0`, `correlation_weight=0`,
`positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled cosine
horizon (`total_steps_estimate=75300`).

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_021755_0f0b1dd1`

| n samples | seed | train knn | test knn | test trust | test dist corr | train time | samples/sec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100000 | 42 | 0.1833 | 0.1580 | 0.7374 | 0.7742 | 673.7s | 7125 |
| 100000 | 43 | 0.1791 | 0.1590 | 0.7374 | 0.8549 | 671.8s | 7145 |
| 100000 | 44 | 0.1870 | 0.1560 | 0.7371 | 0.7738 | 671.1s | 7153 |

Interpretation: the best 50k recipe transferred positively to 100k. Test KNN
improved from the 50k replicate mean (`0.1446`) to `0.1580`, while
trustworthiness improved from `0.7232` to `0.7374`. Distance correlation fell
relative to the 50k pos-ratio sweep, so the immediate next block should validate
the 100k result across seeds and then test whether `pos_ratio` around `0.15-0.25`
can recover more global distance structure without giving up the local KNN gain.

100k replicate aggregate: mean test KNN `0.1577`, stdev `0.0015`; mean
trustworthiness `0.7373`, stdev `0.0002`; mean distance correlation `0.8010`,
stdev `0.0467`. This is a stable 100k baseline. The next block will keep the
same 100k sample scale and run a narrow `pos_ratio` sweep (`0.15`, `0.25`,
`0.35`) on seed 42, with scaled cosine horizons, to map the local/global tradeoff
before increasing rows or width.

### 100k binary-target positive-ratio sweep

Settings: 100k pile/mxbai sample, seed 42, 1024x3 residual bottleneck projector,
`a=1.0`, `b=1.0`, `correlation_weight=0`, `positive_target_mode=binary`, 60
epochs, scaled cosine horizon.

| pos ratio | cosine steps | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.15 | 100320 | 0.1848 | 0.1622 | 0.7393 | 0.7159 | 862.8s |
| 0.20 | 75300 | 0.1833 | 0.1580 | 0.7374 | 0.7742 | 673.7s |
| 0.25 | 60120 | 0.1815 | 0.1580 | 0.7335 | 0.7605 | 570.9s |
| 0.35 | 42960 | 0.1785 | 0.1598 | 0.7347 | 0.7467 | 457.2s |

Interpretation: on seed 42, `pos_ratio=0.15` is the best local-neighborhood
setting at 100k, improving test KNN to `0.1622` and trustworthiness to `0.7393`.
The tradeoff is a sharp drop in distance correlation (`0.7159`). Since the
absolute KNN gain over the replicated `0.20` baseline is modest but meaningful,
the next step is to replicate `0.15` across seeds 43/44 before promoting it. The
`0.35` run also reported 2 invalid negatives in the 1000-edge validation sample;
this is probably a low-rate sampler/validation issue, but should be inspected
before relying on very large precomputed negative sets.

100k `pos_ratio=0.15` replicates:

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1848 | 0.1622 | 0.7393 | 0.7159 | 862.8s |
| 43 | 0.1846 | 0.1626 | 0.7394 | 0.8351 | 859.6s |
| 44 | 0.1848 | 0.1552 | 0.7342 | 0.7307 | 860.4s |

Aggregate: mean test KNN `0.1600`, stdev `0.0042`; mean trustworthiness
`0.7376`, stdev `0.0030`; mean distance correlation `0.7606`, stdev `0.0649`.
Interpretation: `pos_ratio=0.15` has slightly higher mean KNN than `0.20`, but
it is much noisier and loses distance correlation. Keep `0.20` as the safer
scale recipe for larger row-count transfers; retain `0.15` as a local-quality
variant to revisit once the negative sampler and global-structure objective are
cleaner.

### 200k transfer of safer 100k recipe

Settings: 200k pile/mxbai sample, seed 42, 160k/40k train/test split, 1024x3
residual bottleneck projector, `a=1.0`, `b=1.0`, `correlation_weight=0`,
`positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled cosine
horizon (`total_steps_estimate=150600`).

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_035733_a26e212e`

| n samples | seed | train knn | test knn | test trust | test dist corr | train time | samples/sec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200000 | 42 | 0.1988 | 0.1760 | 0.7484 | 0.8704 | 1377.9s | 6967 |
| 200000 | 43 | 0.1798 | 0.1745 | 0.7477 | 0.7716 | 1379.6s | 6958 |
| 200000 | 44 | 0.1750 | 0.1701 | 0.7439 | 0.8424 | 1381.8s | 6948 |

Interpretation: the safer `pos_ratio=0.20` recipe transferred strongly from
100k to 200k. Test KNN rose from the 100k replicate mean `0.1577` to `0.1760`,
trustworthiness improved to `0.7484`, and distance correlation improved to
`0.8704`. Graph prep and edge sampling also fit locally without low-memory mode:
4.04M positive edges, 20.2M sampled negatives, 2468 batches per epoch. Next step:
replicate 200k seeds 43/44 before increasing row count again.

200k replicate aggregate: mean test KNN `0.1735`, stdev `0.0031`; mean
trustworthiness `0.7467`, stdev `0.0024`; mean distance correlation `0.8281`,
stdev `0.0509`; mean train time `1379.8s`. This is a clear improvement over the
100k `pos_ratio=0.20` mean KNN `0.1577`, but variance is larger than the 100k
baseline. Seeds 43/44 each reported 1 invalid negative in the 1000-edge
validation sample, so the next work should include a sampler audit while
continuing cautious row-count transfer.

Sampler audit note: the invalid negatives were expected from the implementation,
not a validation false positive. `sample_negative_edges_worker` only excluded
self-pairs and relied on low collision probability for neighbor pairs. Patched
the sampler to rejection-sample against each node's adjacency set before future
runs. The in-flight 300k run had already loaded the old sampler; subsequent runs
should show zero invalid negatives by construction.

### 300k transfer, pre sampler-fix process

Settings: 300k pile/mxbai sample, seed 42, 240k/60k train/test split, 1024x3
residual bottleneck projector, `positive_target_mode=binary`, `pos_ratio=0.20`,
60 epochs, scaled cosine horizon (`total_steps_estimate=223440`). This process
started before the negative-sampler rejection fix was loaded, although its
1000-edge validation sample had zero invalid negatives.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_050902_e7b85749`

| n samples | seed | train knn | test knn | test trust | test dist corr | train time | samples/sec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300000 | 42 | 0.1770 | 0.1704 | 0.7482 | 0.8585 | 2006.3s | 7177 |

Interpretation: 300k did not improve over the 200k replicate mean (`0.1735`) or
the 200k seed-42 run (`0.1760`). Because this run used the old negative sampler
and the drop is not large, rerun 300k seed 42 with the fixed sampler before
calling this a plateau.

### 300k transfer, fixed sampler

Settings match the previous 300k run, but with the negative sampler fix loaded.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_054320_e7b85749`

| n samples | seed | train knn | test knn | test trust | test dist corr | train time | samples/sec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300000 | 42 | 0.1748 | 0.1710 | 0.7529 | 0.8313 | 2017.6s | 7137 |

Interpretation: the fixed sampler produced clean negative validation and better
trustworthiness, but did not recover the 200k KNN. For the current 1024x3,
`pos_ratio=0.20`, 60-epoch recipe, 200k looks like the current best row-count
sweet spot. Next branch: test model capacity at 200k before increasing rows.

### 200k capacity probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 2048x3
residual bottleneck projector (`11.15M` params), `positive_target_mode=binary`,
`pos_ratio=0.20`, 60 epochs, scaled cosine horizon (`total_steps_estimate=150600`).

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_061802_0f347154`

| hidden dim | n params | train knn | test knn | test trust | test dist corr | train time | samples/sec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 2.82M | 0.1800 | 0.1760 | 0.7484 | 0.8704 | 1377.9s | 6967 |
| 2048 | 11.15M | 0.1850 | 0.1761 | 0.7476 | 0.8653 | 2092.2s | 4588 |

Interpretation: increasing width improved train KNN but did not materially
improve held-out KNN at 200k, and it reduced throughput by about 34%. This
suggests width alone is not the next lever at this row count/schedule. A 300k
2048 probe is still useful because it tests the large-projector premise under
more data; if that also fails to improve held-out KNN, prioritize objective,
sampling, or evaluation-neighborhood changes over simple width increases.

### 300k capacity-plus-data probe

Settings: 300k pile/mxbai sample, seed 42, fixed negative sampler, 2048x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=223440`).

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_065359_8e27027a`

| n samples | hidden dim | n params | train knn | test knn | test trust | test dist corr | train time | samples/sec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300000 | 1024 | 2.82M | 0.1748 | 0.1710 | 0.7529 | 0.8313 | 2017.6s | 7137 |
| 300000 | 2048 | 11.15M | 0.1808 | 0.1759 | 0.7488 | 0.8601 | 3049.8s | 4722 |

Interpretation: at 300k, the wider projector recovers the 200k KNN level and
improves over the 300k 1024 run, but it still does not beat the 200k 1024
seed-42 result (`0.1760`) or clearly exceed the 200k mean (`0.1735`) enough to
justify width as the primary next lever. Pivot to sampling pressure/objective
variants at the 200k sweet spot.

### 200k sampling-pressure probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.15`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=197460`).

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_074605_40f822b7`

| pos ratio | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.1800 | 0.1760 | 0.7484 | 0.8704 | 1377.9s |
| 0.15 | 0.1803 | 0.1744 | 0.7447 | 0.8634 | 1765.7s |

Interpretation: unlike the 100k seed-42 probe, stronger negative pressure did
not improve 200k KNN and cost runtime. Keep `pos_ratio=0.20` as the 200k default.
Next branch: objective curve/UMAP-distance parameters.

### 200k objective-curve probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=150600`), standard UMAP curve parameters
for `min_dist=0.1`, `spread=1.0` (`a=1.576943460405378`,
`b=0.8950608781227859`), and `correlation_weight=0.0`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_081715_27580f3c`

| curve | train knn | test knn | test trust | test dist corr | train time |
| --- | ---: | ---: | ---: | ---: | ---: |
| `a=1,b=1` | 0.1800 | 0.1760 | 0.7484 | 0.8704 | 1377.9s |
| UMAP `min_dist=0.1,spread=1.0` | 0.1799 | 0.1741 | 0.7456 | 0.8050 | 1386.6s |

Interpretation: the standard UMAP curve did not improve the 200k sweet spot and
reduced global distance correlation. Keep `a=1,b=1` as the default for this
series. Next branch: add a modest correlation term at the 200k default recipe to
test whether global regularization can improve distance structure without
damaging held-out local neighborhoods.

### 200k correlation-weight stability probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=150600`), `a=1,b=1`,
`correlation_weight=50.0`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_084117_b93bbb9b`

Outcome: graph prep and negative validation completed cleanly, but training
diverged at step about 25.7k with repeated non-finite losses and the runner
aborted after 100 consecutive skipped batches. No `results.json` was produced.
The run inherited `correlation_distance_transform=log1p` from the config.

Interpretation: `correlation_weight=50.0` is above the current stable range for
the 200k recipe even with log-transformed distances. Step down by an order of
magnitude before judging whether the correlation term is useful.

Follow-up: `correlation_weight=5.0` also diverged, this time at step about
14.2k, after clean graph prep and clean negative validation.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_084724_c0737378`

Interpretation: correlation regularization is not merely too large at 50; even
5 is unstable with `log1p` distances. Try the conservative default-scale weight
(`0.1`) before changing optimization settings.

Follow-up: `correlation_weight=0.1` also diverged, at step about 5.8k.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_085150_1f8489b9`

Interpretation: the current correlation loss path is unstable at the default
learning rate even at a small weight. Before abandoning correlation
regularization, test whether a lower learning rate stabilizes the branch.

Follow-up: `correlation_weight=0.1` with `learning_rate=1e-4` also diverged,
at step about 16.2k.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_085519_e57e980f`

Interpretation: lowering the learning rate did not make the current correlation
regularizer usable. Pause this branch until the correlation loss is made more
diagnosable or numerically conservative. Next branch: graph density, because it
is directly scale-relevant and does not require objective-code changes.

### 200k graph-density probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=300000`), `a=1,b=1`,
`correlation_weight=0.0`, `n_neighbors=30`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_085957_baf24fdb`

| n_neighbors | train knn | test knn | test trust | test dist corr | train time | samples/sec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1800 | 0.1760 | 0.7484 | 0.8704 | 1377.9s | 6967 |
| 30 | 0.1885 | 0.1806 | 0.7537 | 0.8564 | 2880.8s | 3332 |

Interpretation: increasing graph density improved held-out KNN and
trustworthiness, at about 2.1x train time and with some distance-correlation
cost. This is the first clear improvement over the 200k k=15 seed-42 sweet spot
after the capacity/sampling/objective probes. Replicate seeds 43/44 before
treating k=30 as the new default.

Seed 43 replicate:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_094850_72c9b563`

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1885 | 0.1806 | 0.7537 | 0.8564 | 2880.8s |
| 43 | 0.1908 | 0.1831 | 0.7538 | 0.8010 | 2834.8s |

Interim interpretation: k=30 replicated upward on held-out KNN and matched
trustworthiness. Distance correlation is lower for seed 43, so the tradeoff is
not settled, but the local-neighborhood signal is now strong enough to run seed
44 and compute a three-seed aggregate.

Seed 44 replicate:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_103647_58c976c7`

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1885 | 0.1806 | 0.7537 | 0.8564 | 2880.8s |
| 43 | 0.1908 | 0.1831 | 0.7538 | 0.8010 | 2834.8s |
| 44 | 0.1838 | 0.1798 | 0.7550 | 0.8509 | 2831.5s |

Aggregate:

| n_neighbors | mean test knn | stdev | mean trust | mean dist corr | mean train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1735 | 0.0031 | 0.7467 | 0.8281 | 1379.8s |
| 30 | 0.1812 | 0.0017 | 0.7542 | 0.8361 | 2849.1s |

Interpretation: k=30 is now the strongest 200k recipe and improves both mean
KNN and trustworthiness over the k=15 three-seed baseline. The distance
correlation mean is also slightly higher than the k=15 aggregate, despite the
lower seed-43 value. Because k=30 costs about 2.1x train time, test k=20 before
moving denser; k=20 may capture most of the gain with less edge cost.

### 200k k=20 graph-density probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=200000`), `a=1,b=1`,
`correlation_weight=0.0`, `n_neighbors=20`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_112456_d3fc574e`

| n_neighbors | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1800 | 0.1760 | 0.7484 | 0.8704 | 1377.9s |
| 20 | 0.1841 | 0.1780 | 0.7515 | 0.8475 | 1854.5s |
| 30 | 0.1885 | 0.1806 | 0.7537 | 0.8564 | 2880.8s |

Interpretation: k=20 improves over k=15 but does not capture most of the k=30
seed-42 gain. Since the graph-density curve is still improving at k=30, launch
k=40 seed 42 to test whether denser supervision continues to pay or begins
over-smoothing.

### 200k k=40 graph-density probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=400000`), `a=1,b=1`,
`correlation_weight=0.0`, `n_neighbors=40`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_115638_0985a6ce`

| n_neighbors | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1800 | 0.1760 | 0.7484 | 0.8704 | 1377.9s |
| 20 | 0.1841 | 0.1780 | 0.7515 | 0.8475 | 1854.5s |
| 30 | 0.1885 | 0.1806 | 0.7537 | 0.8564 | 2880.8s |
| 40 | 0.1892 | 0.1839 | 0.7516 | 0.8277 | 3844.6s |

Interpretation: k=40 is the best seed-42 KNN so far, but trust and distance
correlation are lower than k=30 seed 42, and train time is materially higher.
Replicate at least seed 43 before deciding whether k=40 should replace k=30 or
serve as a local-KNN variant.

Seed 43 replicate:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_130144_cb1e9be8`

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1892 | 0.1839 | 0.7516 | 0.8277 | 3844.6s |
| 43 | 0.1927 | 0.1876 | 0.7562 | 0.7781 | 3853.3s |

Interim interpretation: k=40 replicated upward for local KNN and trust, but
distance correlation dropped sharply on seed 43. Run seed 44 to complete the
aggregate and decide whether k=40 is the default or a local-neighborhood
variant.

Seed 44 replicate:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_140656_3352461c`

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1892 | 0.1839 | 0.7516 | 0.8277 | 3844.6s |
| 43 | 0.1927 | 0.1876 | 0.7562 | 0.7781 | 3853.3s |
| 44 | 0.1875 | 0.1812 | 0.7558 | 0.8557 | 3842.3s |

Aggregate:

| n_neighbors | mean test knn | stdev | mean trust | mean dist corr | mean train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1735 | 0.0031 | 0.7467 | 0.8281 | 1379.8s |
| 30 | 0.1812 | 0.0017 | 0.7542 | 0.8361 | 2849.1s |
| 40 | 0.1842 | 0.0032 | 0.7545 | 0.8205 | 3846.8s |

Interpretation: k=40 is the best local-neighborhood setting so far, improving
mean held-out KNN by about 0.003 over k=30 and about 0.011 over k=15. The cost is
real: about 1.35x k=30 train time and a noisier, lower distance-correlation
mean. Treat k=40 as the current local-KNN variant, but keep k=30 as the balanced
default until a scale transfer settles the local/global tradeoff. Next run a
300k k=30 seed-42 scale probe; earlier 300k k=15 plateaued, and graph density is
the first lever that clearly improved 200k.

### 300k k=30 scale-transfer probe

Settings: 300k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=450000`), `a=1,b=1`,
`correlation_weight=0.0`, `n_neighbors=30`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_151228_8ea30696`

| rows | k | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200k | 30 | 0.1885 | 0.1806 | 0.7537 | 0.8564 | 2880.8s |
| 300k | 30 | 0.1824 | 0.1776 | 0.7539 | 0.7633 | 4196.4s |

Interpretation: the denser k=30 graph does not obviously transfer the row-count
branch upward. Trustworthiness holds, but local KNN drops below the 200k k=30
seed-42 result and global distance correlation falls sharply. This makes blind
row-count scaling a poor next use of GPU time. Return to mapping the 200k graph
density curve with a k=50 seed-42 probe; if k=50 improves over k=40, replicate
the denser local-KNN branch before attempting another larger-row transfer.

### 200k k=50 graph-density probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=500000`), `a=1,b=1`,
`correlation_weight=0.0`, `n_neighbors=50`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_162326_1b67b521`

| k | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1800 | 0.1760 | 0.7484 | 0.8704 | 1377.9s |
| 20 | 0.1841 | 0.1780 | 0.7515 | 0.8475 | 1854.5s |
| 30 | 0.1885 | 0.1806 | 0.7537 | 0.8564 | 2880.8s |
| 40 | 0.1892 | 0.1839 | 0.7516 | 0.8277 | 3844.6s |
| 50 | 0.1924 | 0.1848 | 0.7551 | 0.8600 | 4878.5s |

Interpretation: k=50 is a real positive seed-42 density probe. It improves
local KNN over k=40 and, unlike the k=40 seed-42 result, restores distance
correlation near the k=15/k=30 range. Runtime is high, so do not adopt from one
seed, but replicate seed 43 immediately. If k=50 replicates, it becomes the
leading 200k local+global recipe and should be the density setting to revisit
for row scaling or capacity.

Seed 43 replicate:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_174545_19056c51`

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1924 | 0.1848 | 0.7551 | 0.8600 | 4878.5s |
| 43 | 0.1937 | 0.1881 | 0.7561 | 0.7898 | 4880.2s |

Interim interpretation: k=50 replicated the local-quality gain. The first two
seeds average `0.1865` test KNN, above the k=40 three-seed mean `0.1842` and
k=30 mean `0.1812`. Distance correlation remains seed-sensitive, as with k=40,
so run seed 44 to compute the aggregate before deciding whether k=50 replaces
k=40 as the leading local-KNN recipe.

Seed 44 replicate:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_190800_5fa36da5`

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1924 | 0.1848 | 0.7551 | 0.8600 | 4878.5s |
| 43 | 0.1937 | 0.1881 | 0.7561 | 0.7898 | 4880.2s |
| 44 | 0.1867 | 0.1842 | 0.7570 | 0.8594 | 4873.9s |

Aggregate:

| n_neighbors | mean test knn | stdev | mean trust | mean dist corr | mean train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1735 | 0.0031 | 0.7467 | 0.8281 | 1379.8s |
| 30 | 0.1812 | 0.0017 | 0.7542 | 0.8361 | 2849.1s |
| 40 | 0.1842 | 0.0032 | 0.7545 | 0.8205 | 3846.8s |
| 50 | 0.1857 | 0.0021 | 0.7561 | 0.8364 | 4877.5s |

Interpretation: k=50 is now the strongest 200k density recipe. It improves mean
held-out KNN over k=40, improves trustworthiness, and recovers the
distance-correlation mean to about the k=30 level. The cost is substantial
(`4877.5s`, about 1.7x k=30 and 3.5x k=15), but for quality-first experiments
this is the current default. Next run one k=60 seed-42 boundary probe before
returning to scale/capacity, because the density curve has not clearly peaked
yet.

### 200k k=60 graph-density boundary probe

Settings: 200k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=600000`), `a=1,b=1`,
`correlation_weight=0.0`, `n_neighbors=60`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_203043_a5531928`

| k | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 0.1892 | 0.1839 | 0.7516 | 0.8277 | 3844.6s |
| 50 | 0.1924 | 0.1848 | 0.7551 | 0.8600 | 4878.5s |
| 60 | 0.1926 | 0.1865 | 0.7562 | 0.8549 | 5949.4s |

Interpretation: the density curve is still not clearly peaked. k=60 improves
seed-42 held-out KNN over k=50 while keeping trust and distance correlation
healthy. The throughput cost is steep (`1614 samples/sec` vs k=50's `1968`), but
this is enough to replicate seed 43 before returning to row-scale/capacity
questions.

Seed 43 replicate:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_221100_6006d9fd`

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1926 | 0.1865 | 0.7562 | 0.8549 | 5949.4s |
| 43 | 0.1945 | 0.1863 | 0.7570 | 0.8086 | 5955.6s |

Interim interpretation: k=60 replicated the local-KNN gain. The two-seed mean
test KNN is about `0.1864`, slightly above k=50's three-seed mean `0.1857`, and
trust is also slightly higher. Distance correlation remains seed-sensitive but
not worse than the k=40/k=50 pattern. Run seed 44 to compute the aggregate before
deciding whether the extra runtime is justified.

Seed 44 replicate:
`experiments/results/local_pile_mxbai_100k_pilot_20260511_235114_f09cf63a`

| seed | train knn | test knn | test trust | test dist corr | train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.1926 | 0.1865 | 0.7562 | 0.8549 | 5949.4s |
| 43 | 0.1945 | 0.1863 | 0.7570 | 0.8086 | 5955.6s |
| 44 | 0.1906 | 0.1830 | 0.7586 | 0.8622 | 5956.1s |

Aggregate:

| n_neighbors | mean test knn | stdev | mean trust | mean dist corr | mean train time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.1857 | 0.0021 | 0.7561 | 0.8364 | 4877.5s |
| 60 | 0.1853 | 0.0019 | 0.7572 | 0.8419 | 5953.7s |

Interpretation: k=60 does not justify its extra cost. It slightly improves
trustworthiness and distance correlation over k=50, but mean held-out KNN is a
touch lower, and runtime is about 22% higher. Keep k=50 as the quality-first
200k density default. The next scale-relevant question is whether the k=50
density setting transfers upward where k=30 did not, so run a 300k k=50 seed-42
probe before spending more on capacity.

### 300k k=50 scale-transfer probe

Settings: 300k pile/mxbai sample, seed 42, fixed negative sampler, 1024x3
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs, scaled
cosine horizon (`total_steps_estimate=750000`), `a=1,b=1`,
`correlation_weight=0.0`, `n_neighbors=50`.

Run:
`experiments/results/local_pile_mxbai_100k_pilot_20260512_013143_e0c933fd`

| setting | train knn | test knn | test trust | test dist corr | train time | throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200k k=50 seed 42 | 0.1924 | 0.1848 | 0.7551 | 0.8600 | 4878.5s | 1968 samples/s |
| 300k k=30 seed 42 | 0.1824 | 0.1776 | 0.7539 | 0.7633 | 4196.4s | 3432 samples/s |
| 300k k=50 seed 42 | 0.1869 | 0.1822 | 0.7570 | 0.8364 | 7280.4s | 1978 samples/s |

Interpretation: k=50 transfers better than k=30 at 300k, but still does not
beat the 200k k=50 seed-42 holdout quality. The row-scale branch is not ready
for blind larger samples; repeated runs are also recomputing the kNN graph and
negative samples from scratch. The next engineering step should be graph/edge
artifact caching keyed by dataset slice, split seed, `n_neighbors`, and sampler
settings. After that, rerun targeted scale probes with reusable artifacts rather
than spending most of each experiment rebuilding the same graph.

### Existing 150M FAISS artifacts

Local files found:

- `/data/checkpoints/pumap/faiss_ivf_pq_150m.index`: FAISS `IndexIVFPQ`,
  `ntotal=150000000`, `d=384`, about `7.8GB`.
- `/data/checkpoints/pumap/edges_150m_k15.npz`: directed uniform kNN edge list,
  `k=15`, about `6.9GB` compressed. Stored arrays are `sources`, `targets`,
  `weights`, `n_nodes`, `k`, and `nprobe`.

These artifacts were built by `build_150m_index_modal.py` over the older
384-dimensional `all-MiniLM-L6-v2` training mix:
FineWeb, RedPajama, and Pile, 50M rows each. They are not directly compatible
with the current local Pile `mxbai-edge-32m` 64-dimensional experiments.

Strategic implication: the 150M index is useful when we return to the MiniLM
embedding space and want a large-corpus neighbor oracle or transductive edge
source. It should not be treated as the cache substrate for current mxbai
holdout sweeps. For disciplined holdout experiments, caches still need to be
keyed to the exact embedding source, row subset/split, dimensionality, graph
parameters, and negative sampler version to avoid train/test leakage and stale
artifact reuse.

### Local graph cache implementation

Implemented and pushed to `latent-basemap` main in commit `af65827`
(`Add local graph artifact cache`).

What changed:

- Added opt-in `data.use_graph_cache` and `data.graph_cache_dir`.
- Added `experiments/artifact_cache.py`, which builds an exact train-matrix
  content hash and cache key from data identity, train shape/dtype/hash,
  `n_neighbors`, metric, negative sampler version, negatives-per-positive, and
  sampler seed.
- Added `experiments/configs/local_pile_mxbai_cached.yaml` as the reusable local
  mxbai recipe.
- Wired `ParametricUMAP.fit()` to load/write cached `P_sym` and negative edges.
- Updated run manifests to record cache paths and whether `P_sym`/negatives
  exist by the end of the run.
- Fixed an existing issue where balanced negative sampling ignored
  `train.n_processes` and always used the default worker count.

Validation:

- `uv run python -m experiments.run_experiment experiments/configs/local_pile_mxbai_cached.yaml --dry-run`
- CPU smoke run with synthetic data wrote `/tmp/latent-basemap-cache-smoke/...`
  cache artifacts.
- Repeated CPU smoke run loaded both cached `P_sym` and cached negatives; result
  manifest reported `p_sym_exists=true` and `negatives_exists=true`.
- `uv run python -m compileall experiments basemap/pumap/parametric_umap`

Next experiment schedule with cache:

1. Warm/cache the 200k k=50 seed-42 artifact using
   `experiments/configs/local_pile_mxbai_cached.yaml`. This should reproduce
   the prior quality-first default and create reusable artifacts for capacity
   probes.
2. Run 200k k=50 width/depth probes against the same cached graph:
   `hidden_dim=2048,n_layers=3`, then `hidden_dim=1024,n_layers=4`. Validate
   whether capacity improves held-out KNN without changing data/graph.
3. If capacity helps, run one 300k k=50 capacity probe with cache enabled. If
   capacity does not help, avoid larger row counts until we understand the
   scale-transfer failure.
4. In parallel with training results, inspect cache build/train timing to
   separate graph construction cost from training throughput in future logs.

### Cached 200k k=50 baseline reproduction

Settings: 200k pile/mxbai sample, seed 42, cached holdout graph,
`n_neighbors=50`, 1024x3 residual bottleneck projector,
`positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs,
`total_steps_estimate=500000`, `a=1,b=1`, `correlation_weight=0.0`.

Run:
`experiments/results/local_pile_mxbai_cached_20260520_020026_64cbd554`

Cache key: `be32570ff355244b`; manifest reports both `p_sym_exists=true` and
`negatives_exists=true` after the run.

| setting | train knn | test knn | test trust | test dist corr | train time | throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prior 200k k=50 seed 42 | 0.1924 | 0.1848 | 0.7551 | 0.8600 | 4878.5s | 1968 samples/s |
| cached 200k k=50 seed 42 | 0.1928 | 0.1875 | 0.7583 | 0.8646 | 4884.6s | 1965 samples/s |

Interpretation: the cached path reproduces the prior 200k/k=50 quality and is
slightly better on this run, while keeping training throughput unchanged. The
cache build wrote both graph artifacts, so the next same-data/same-graph
capacity probes can load `P_sym` and negatives directly.

### Cached 200k k=50 width probe: 2048x3

Settings: same cached 200k/k=50 seed-42 graph as above, residual bottleneck
projector with `hidden_dim=2048,n_layers=3` (`11,153,922` parameters),
`positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs,
`total_steps_estimate=500000`, `a=1,b=1`, `correlation_weight=0.0`.

Run:
`experiments/results/local_pile_mxbai_cached_20260520_032247_d3b7973c`

| setting | params | train knn | test knn | test trust | test dist corr | train time | throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024x3 cached baseline | 2,824,450 | 0.1928 | 0.1875 | 0.7583 | 0.8646 | 4884.6s | 1965 samples/s |
| 2048x3 width probe | 11,153,922 | 0.1963 | 0.1893 | 0.7577 | 0.8482 | 7144.2s | 1344 samples/s |

Interpretation: width improves held-out KNN by about `0.0019`, but costs about
46% more training time and reduces distance correlation. The gain is real enough
to keep capacity on the table, but not strong enough to justify jumping to
larger row counts solely with width. Run the planned 1024x4 depth probe before
deciding whether capacity helps enough to revisit 300k.

### Cached 200k k=50 depth probe: 1024x4

Settings: same cached 200k/k=50 seed-42 graph as above, residual bottleneck
projector with `hidden_dim=1024,n_layers=4` (`3,415,042` parameters),
`positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs,
`total_steps_estimate=500000`, `a=1,b=1`, `correlation_weight=0.0`.

Run:
`experiments/results/local_pile_mxbai_cached_20260520_052245_633ee92e`

| setting | params | train knn | test knn | test trust | test dist corr | train time | throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024x3 cached baseline | 2,824,450 | 0.1928 | 0.1875 | 0.7583 | 0.8646 | 4884.6s | 1965 samples/s |
| 1024x4 depth probe | 3,415,042 | 0.1937 | 0.1875 | 0.7618 | 0.8498 | 5056.6s | 1899 samples/s |
| 2048x3 width probe | 11,153,922 | 0.1963 | 0.1893 | 0.7577 | 0.8482 | 7144.2s | 1344 samples/s |

Interpretation: depth improves trustworthiness but does not improve held-out
KNN. Width is the only tested capacity branch that improves local preservation,
but the gain is small and expensive. Because the ultimate question is whether
capacity helps scale transfer, run one 300k k=50 `2048x3` probe before further
architecture sweeps. If that does not beat the 300k `1024x3` result clearly,
pause row scaling and investigate objective/sampling/eval effects instead.

### Cached 300k k=50 width scale-transfer probe: 2048x3

Settings: 300k pile/mxbai sample, seed 42, cached holdout graph,
`n_neighbors=50`, 2048x3 residual bottleneck projector (`11,153,922`
parameters), `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs,
`total_steps_estimate=750000`, `a=1,b=1`, `correlation_weight=0.0`.

Run:
`experiments/results/local_pile_mxbai_cached_20260520_064808_8f4f46cf`

Cache key: `dd3b658aa05d1459`; manifest reports both `p_sym_exists=true` and
`negatives_exists=true` after the run.

| setting | params | train knn | test knn | test trust | test dist corr | train time | throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300k k=50 1024x3 | 2,824,450 | 0.1869 | 0.1822 | 0.7570 | 0.8364 | 7280.4s | 1978 samples/s |
| 300k k=50 2048x3 | 11,153,922 | 0.1900 | 0.1842 | 0.7536 | 0.8531 | 10825.0s | 1330 samples/s |
| 200k k=50 1024x3 cached | 2,824,450 | 0.1928 | 0.1875 | 0.7583 | 0.8646 | 4884.6s | 1965 samples/s |
| 200k k=50 2048x3 cached | 11,153,922 | 0.1963 | 0.1893 | 0.7577 | 0.8482 | 7144.2s | 1344 samples/s |

Interpretation: width improves the 300k held-out KNN by about `0.0020` over
the 300k 1024x3 result, but the 300k branch still trails the cached 200k
baseline and costs about 49% more than 300k 1024x3. This is not strong enough
to justify further blind row scaling. The next useful branch is objective and
sampling diagnostics on the cached 200k graph, where each run is cheaper and
the graph is fixed.

### Cached 200k k=50 sampling-ratio diagnostic: pos_ratio 0.30, 60 epochs

Settings: same cached 200k/k=50 seed-42 graph, 1024x3 residual bottleneck
projector, `positive_target_mode=binary`, `pos_ratio=0.30`, 60 epochs,
`total_steps_estimate=500000`, `a=1,b=1`, `correlation_weight=0.0`.

Run:
`experiments/results/local_pile_mxbai_cached_20260520_094944_f3636163`

| setting | pos ratio | batches/epoch | train knn | test knn | test trust | test dist corr | train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.20 | 8477 | 0.1928 | 0.1875 | 0.7583 | 0.8646 | 4884.6s |
| diagnostic | 0.30 | 5651 | 0.1789 | 0.1787 | 0.7557 | 0.7902 | 3557.2s |

Interpretation: increasing the positive ratio to 0.30 at fixed epochs is much
worse. This result is confounded by fewer optimizer steps (`5651*60` vs
`8477*60`), but it is still a useful warning: fewer negatives/steps did not
improve local preservation. Run a matched-step-ish `pos_ratio=0.30,n_epochs=90`
probe before concluding whether the ratio itself or the reduced step count is
responsible.

### Cached 200k k=50 sampling-ratio diagnostic: pos_ratio 0.30, 90 epochs

Settings: same cached 200k/k=50 seed-42 graph, 1024x3 residual bottleneck
projector, `positive_target_mode=binary`, `pos_ratio=0.30`, 90 epochs,
`total_steps_estimate=500000`, `a=1,b=1`, `correlation_weight=0.0`. This gives
about `5651*90 = 508590` optimizer steps, close to the baseline
`8477*60 = 508620`.

Run:
`experiments/results/local_pile_mxbai_cached_20260520_105018_64e06757`

| setting | pos ratio | epochs | approx steps | train knn | test knn | test trust | test dist corr | train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.20 | 60 | 508620 | 0.1928 | 0.1875 | 0.7583 | 0.8646 | 4884.6s |
| fixed epoch | 0.30 | 60 | 339060 | 0.1789 | 0.1787 | 0.7557 | 0.7902 | 3557.2s |
| matched-step-ish | 0.30 | 90 | 508590 | 0.1899 | 0.1833 | 0.7537 | 0.8101 | 5334.2s |

Interpretation: matching optimizer-step count recovers some quality, but
`pos_ratio=0.30` still underperforms the 0.20 baseline on KNN, trustworthiness,
and distance correlation. Keep `pos_ratio=0.20` as the default; the next
diagnostic should adjust optimizer/schedule rather than pushing positive ratio
higher.

### Cached 200k k=50 optimizer diagnostic: learning_rate 0.0005

Settings: same cached 200k/k=50 seed-42 graph, 1024x3 residual bottleneck
projector, `positive_target_mode=binary`, `pos_ratio=0.20`, 60 epochs,
`learning_rate=0.0005`, `total_steps_estimate=500000`, `a=1,b=1`,
`correlation_weight=0.0`.

Run:
`experiments/results/local_pile_mxbai_cached_20260520_122014_e7a8f1ec`

| setting | lr | train knn | test knn | test trust | test dist corr | train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.0010 | 0.1928 | 0.1875 | 0.7583 | 0.8646 | 4884.6s |
| lower LR | 0.0005 | 0.1944 | 0.1853 | 0.7566 | 0.7752 | 4776.1s |

Interpretation: lower LR does not help. It increases train KNN slightly but
reduces held-out KNN and sharply worsens distance correlation, suggesting worse
generalization/global geometry rather than a smoother optimization path. Test
`learning_rate=0.002` once before returning to the baseline LR.
