# Basemap research and implementation review — 2026-07-13

## Executive verdict

The central research direction is worth continuing. A reusable parametric map,
evaluated on held-out projections and coarse spatial structure rather than only
exact nearest-neighbour overlap, remains a strong product and research thesis.
The program has also made several unusually good methodological moves: it
persisted maps and models, introduced full-corpus neighbours, established
floors, corrected earlier evaluation defects, added held-out queries, measured
stability, and changed the scale path in response to a measured bottleneck.

The current order of operations is not safe, however. The program has moved
from method validation into 15M/50M/150M scale engineering while several
foundational assumptions are false in the code:

1. The low-dimensional similarity is not the UMAP kernel described by the
   implementation or plans.
2. The cosine learning-rate horizon is much shorter than the training loop, so
   82–90% of many large runs performs no parameter updates.
3. The A3 “ffr” gate calculated recall@10, not fixed-fraction recall.
4. “5% anchor hold” samples from all rows and requires a full teacher; it is not
   sparse landmark anchoring and cannot implement the planned 8M→25M growth.
5. The proposed balanced 50M MiniLM matrix does not share node IDs with a
   prefix-filtered 150M graph.
6. The scale scorer does not have bounded memory at 150M and omits required
   projection and density measurements.
7. The legacy host sampler ignores `weighted_edge_sampling`, so the completed
   host 15M run and the hybrid run do not train the same frozen recipe.

The recommendation is therefore **continue the research, but pause new 50M,
150M, and 25M headline runs until a correctness rebaseline is complete**. Treat
the current 15M artifacts as engineering probes under a legacy graph-layout
objective, not as clean evidence for parametric UMAP scaling. The most valuable
next result is a corrected, reproducible 200k→2M comparison against the missing
out-of-sample baselines, not a larger map.

| Area | Verdict | Reason |
| --- | --- | --- |
| Product/research thesis | Continue | Held-out projection has real signal and a shared coordinate system remains useful. |
| Current objective attribution | Stop and correct | The implemented low-D kernel is not UMAP. |
| Existing empirical maps | Preserve, relabel | They are valid outputs of a custom neural graph-layout surrogate and remain useful for comparisons within that exact implementation. |
| 50M/150M scale ladder | Hold | Graph identity, scoring, effective-step, sampler, and memory gates are unresolved. |
| Sparse anchored growth | Redesign | The current API performs whole-teacher regression and cannot address a subset of old rows. |
| Jina production atlas | Hold | The training corpus and Latent Scope use materially different prompt conventions. |

## Scope and evidence

This review covered:

- the current training, edge-sampling, persistence, and evaluation paths in
  `gsv:/home/enjalot/code/latent-basemap`;
- the plans and research history in
  [plan-basemap-research.md](plan-basemap-research.md),
  [plan-basemap-atlas.md](plan-basemap-atlas.md),
  [plan-basemap-100m.md](plan-basemap-100m.md),
  [the Phase A audit](../logs/process/2026-07-11_phaseA-recipe-freeze-audits.md),
  [the Phase B ladder log](../logs/process/2026-07-13_phaseB-minilm-ladder.md),
  and [the projection integration log](../logs/process/2026-07-11_latentscope-basemap-projection.md);
- the active Phase B artifacts and ad hoc scorers under
  `gsv:/data/latent-basemap/track1/`;
- the MiniLM graph and substrate artifacts under
  `gsv:/data/checkpoints/pumap/` and `gsv:/data/latent-basemap/`;
- focused numerical checks of the objective, training-step arithmetic, graph
  metadata, and MiniLM covariance spectrum.

The existing CPU suite passes: **43 passed, 4 warnings in 360.23 seconds**.
That is useful regression evidence, but the suite does not test the UMAP-kernel
formula, schedule/loop agreement, legacy weighted sampling, fixed-fraction
recall, sparse anchor IDs, or scale-scorer memory behavior.

No active jobs or existing research artifacts were changed during this review.
The repositories already contained live uncommitted configs/log updates and an
active coordination record; those were left intact.

## What is already on the right track

### 1. The program found the right failure mode in exact recall

The original exact-recall decline with `N` was mostly a measurement-resolution
effect. The correctly computed E3 fixed-fraction result is genuinely useful:
the recorded 0.1% score is 0.564 at 200k and 0.5695 for the 8M nomn seed-42
map. That observation survives this review as an empirical property of the
current objective. It should not be conflated with the broken A3 seed table,
which used a different formula.

### 2. Held-out projection is the strongest positive result

The fixed held-out query protocol and random-projection floor are good science.
The recorded trained 2M projection score of about 0.502 versus a random floor
of 0.00092 demonstrates that the network learns a useful out-of-sample mapping.
This supports the product thesis even if the loss must be renamed or corrected.

### 3. The program has repeatedly corrected its own measurements

The July history records the low-D FAISS cancellation problem, the need for
full-corpus neighbours, the first A5 top-10/`k_frac` mix-up, prompt convention
debt, poor unanchored stability, and the edge/CDF VRAM wall. That willingness to
correct the record is a major strength. The next step is to consolidate those
fixes into a versioned evaluator and tested trainer rather than continuing to
carry them in one-off scripts.

### 4. The hybrid sampler is the right architectural direction

Keeping the feature matrix resident while streaming edge IDs is a sensible
response to the measured k=50 fuzzy-edge wall. Timeout/liveness handling,
thread cleanup, pinned prefetch, and explicit rate logging are all good changes.
The concept should be retained after its distribution and orchestration gates
are repaired.

### 5. The research program distinguishes product, scale, and stability risks

The plans explicitly separate a MiniLM scale proof from the Jina flagship,
recognize that isotropic spaces do not produce stable absolute atlases without
anchoring, and prohibit publishing a prompt-incompatible Jina model. Those are
the right categories. Several implementations do not yet satisfy the written
gates, but the conceptual decomposition is sound.

## P0 correctness findings

### P0.1 — The implemented low-D kernel is not UMAP

**Confidence: confirmed. Impact: foundational.**

`gsv:/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/core.py:856-859`
currently does:

```python
dists = torch.norm(src_embeddings - dst_embeddings, dim=1, p=2 * self.b)
qs = torch.pow(1 + self.a * dists, -1)
```

The comment and UMAP formulation require:

```python
r2 = (src_embeddings - dst_embeddings).square().sum(dim=1)
qs = (1 + self.a * r2.pow(self.b)).reciprocal()
```

Changing the order of a vector norm is not the same as exponentiating its
Euclidean length. For a displacement `(3, 4)`:

| `b` | Current distance term | Intended `||delta||^(2b)` |
| --- | ---: | ---: |
| 1.0 | 5.0000 | 25.0000 |
| 0.895 | 5.1966 | 17.8302 |

At the current `a=b=1`, the trained similarity is `1/(1+a*r)`, while UMAP uses
`1/(1+a*r^2)`. When `b != 1`, the current implementation additionally changes
the geometry to an Lp/quasi-norm rather than changing the radial curve.

Consequences:

- Existing checkpoints are not parametric UMAP checkpoints in the standard
  objective sense. They remain reproducible neural graph-layout models.
- The May `a,b` comparisons did not compare the intended UMAP curves.
- Comparisons to an umap-learn or cuML “ceiling” mix different objectives.
- Recipe and capacity rankings may change after the correction; none should be
  assumed invariant without a small rebaseline.

Required follow-up:

- Add an explicit compatibility switch such as `low_dim_kernel: legacy_lp | umap`.
- Add numerical value and gradient tests for `b=1`, `b=0.895`, zero distance,
  and large distance.
- Preserve old model loading as `legacy_lp`; do not silently change checkpoint
  semantics.
- Run three seeds at 200k for legacy versus corrected kernels, then one 2M
  confirmation before resuming scale work.
- Refer to existing results as “legacy graph-layout objective” in future
  summaries unless and until corrected runs reproduce them.

### P0.2 — Most reported training iterations occur at learning rate zero

**Confidence: confirmed. Impact: very high performance and interpretation.**

The cosine lambda in `core.py:789-797` clamps progress at 1, making the
learning rate exactly zero after `total_steps_estimate`. The epoch loop at
`core.py:820` continues until `n_epochs * len(loader)` is exhausted. It still
runs forwards, correlation calculations, backwards, clipping, and
`optimizer.step()`, but parameters no longer change.

Representative current configs:

| Run | Batches/epoch | Epochs | Loop iterations | LR horizon | Iterations after LR=0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2M E1 5ep | 364,959 | 5 | 1,824,795 | 183,000 | 90.0% |
| 2M E1 10ep | 364,959 | 10 | 3,649,590 | 366,000 | 90.0% |
| 2M E1 20ep | 364,959 | 20 | 7,299,180 | 732,000 | 90.0% |
| 8M nomn, 2ep | 1,479,669 | 2 | 2,959,338 | 500,000 | 83.1% |
| 15M MiniLM, 1ep | 2,829,682 | 1 | 2,829,682 | 500,000 | 82.3% |

The completed host 15M run reports 73,486.7 seconds (20.4 hours), yet only its
first roughly 500k optimizer updates could change the model. The process log's
“matched 2.83M steps” describes loop work, not effective optimization steps.
Likewise, E1 still tested a meaningful 0.5x/1x/2x active-update ladder, but the
budgets were about 183k/366k/732k effective updates rather than the reported
1.8M/3.6M/7.3M loop iterations.

Required follow-up:

- Make `max_train_steps` a supported training parameter and stop immediately
  at the schedule horizon, or derive the schedule from the exact planned loop.
- Fail config validation when loop length and schedule length differ by more
  than a small declared tolerance.
- Persist attempted batches, successful optimizer steps, positive-LR steps,
  non-finite skips, edge draws, and final LR.
- Correct prior step-count language in the research ledger. Keep the E1
  saturation result, but state it in active-update units.

This one fix should remove about 82% of the current 8M/15M trainer wall time and
about 90% of the E1 wall time without changing the resulting weights.

### P0.3 — A disabled correlation loss is still calculated on every batch

**Confidence: confirmed. Impact: performance plus a latent correctness risk.**

The frozen recipe uses `correlation_weight: 0.0`, but `core.py:872-880` always
computes both full-dimensional distance vectors and Pearson correlation. The
helper in `utils/losses.py:32` contains tensor-valued Python conditionals, which
force device synchronization. If the unused correlation becomes NaN, `0 * NaN`
is still NaN and the entire training batch is skipped at `core.py:945`.

Required follow-up:

- Bypass the branch entirely when the weight is zero and use an on-device
  scalar zero only for aggregate logging.
- Add a test in which correlation inputs contain non-finite values while the
  weight is zero; the UMAP loss and update must remain valid.
- Benchmark this change separately. It removes 384-D distance work and at
  least one synchronization from every frozen-recipe batch.

### P0.4 — The A3 full-panel claim used recall@10 in the `ffr` field

**Confidence: confirmed. Impact: one gate is mislabeled, but the recipe choice
probably remains the same.**

`gsv:/data/latent-basemap/track1/score_a3_gate.py:65-67` intersects
`hi_big[:, :10]` with `lo_big[:, :10]`. Fixed-fraction recall should intersect
the true high-D top 10 with **all** `lo_big[:, :k_frac]`.

The artifact makes the error visible: every A3 `ffr` value is essentially
identical to its `recall@10` value (about 0.004–0.005). Correct E3 seed-42
fixed-fraction scores are about 0.5695 for nomn and 0.506 for mn4. Therefore the
July statement “full panel, 3 seeds each” is false for fixed-fraction recall;
only seed 42 has the correct coarse score in the existing E3 artifact.

The frozen nomn decision is not automatically reversed. The implemented
pre-registered boolean used density advantage and purity deficit, and nomn's
purity lead was large: mean purity ratios 0.9939/0.7549 versus
0.8120/0.6208. Corrected ffr is also likely to favor nomn based on seed 42.
What is missing is the claimed three-seed fixed-fraction evidence.

Required follow-up:

- Rescore all six persisted A3 coordinate files with the corrected formula; no
  retraining is necessary.
- Add a synthetic test where top-10 overlap is zero but top-`k_frac` containment
  is one, so recall@10 and ffr cannot be accidentally interchanged.
- Store metric name, formula version, anchor hash, `N`, `k_frac`, and code
  revision in every score artifact.

### P0.5 — Frozen panel v2 is not a versioned, reproducible code path

**Confidence: confirmed. Impact: high.**

There are currently three evaluation layers:

- `experiments/run_experiment.py:264-299` still reports kNN metrics inside a
  5k subsample, the exact defect the consolidated evaluator was intended to
  remove.
- `basemap/eval.py` contains the stronger older panel, including full-corpus
  neighbours, density, triplets, Grassmann, stability, and floors, but it does
  not implement the frozen ffr/purity panel v2.
- The actual decision panel lives in unversioned machine-local scripts such as
  `gsv:/data/latent-basemap/track1/score_a3_gate.py` and `score_minilm.py`.

As a result, a run's `results.json` is not the decision result, and the decision
result cannot be regenerated from a checked-in evaluator plus a config. There
is also a coordinate-key mismatch: the runner writes `ls_index`, while
`basemap.eval.load_coords()` recognizes only optional `row_id` and otherwise
assumes positional alignment.

Required follow-up:

- Implement `PanelV2Config` and all canonical metrics in the repository.
- Make the runner call it explicitly or mark quick metrics as
  `diagnostic_noncanonical` in output and logs.
- Accept both `ls_index` and `row_id`, validate uniqueness/range, and always
  align by ID when present.
- Preserve every coordinate dimension requested by the run; the current loader
  always returns only `x,y`, so the canonical CLI cannot enforce G7 on 3D maps.
- Support an explicit raw-headerless embedding format so MiniLM does not require
  a separate machine-local loader.
- Version the anchor/query/centroid manifests and hash all input IDs.
- Copy only the protocol and reusable code into the repository; large arrays
  can remain at `gsv:` paths referenced by manifests.

### P0.6 — The MiniLM scale scorer is not bounded-memory at 150M

**Confidence: confirmed by code and dimensional analysis. Impact: blocks Gate B/C.**

`gsv:/data/latent-basemap/track1/score_minilm.py` calls
`e4_projection.external_knn()`. That function takes top-k from each million-row
corpus block, appends every block's candidates, concatenates all candidates,
and only then reduces to global top-k. Because `k_frac = 0.001*N`, candidate
memory grows roughly quadratically in `N`.

At 150M, a 500-query chunk has 150 corpus blocks and `k=150,000`. The
concatenated distance and int64-ID tensors are approximately **135 GB on the
GPU** before other tensors. The stored `hi_big` and `lo_big` arrays are another
12 GB each on the host for 10k anchors. This cannot run on the 32 GB target GPU.

The scorer also:

- calls `gpu_score`, which materializes the full fp32 corpus on the GPU and
  skips density on OOM;
- does not load `minilm_queries.npy` or project them through the model, so the
  required projection metric is absent;
- omits the collapse/norm guards required by the written gate.

Required follow-up:

- Merge global top-k after every corpus block instead of retaining candidates
  from all prior blocks.
- Process anchors in small chunks and accumulate ffr/purity aggregates; never
  keep both 10k-by-`k_frac` matrices.
- For high-D purity, accumulate label matches from the current exact top-k and
  discard IDs after each anchor chunk.
- Implement exact chunked k=15 radii for density and query-to-corpus projection
  scoring through the saved model.
- Validate the streamed implementation against the current exact 2M path:
  identical ffr/purity to three decimals and density to two decimals, matching
  the written B4 gate.

Gate B is not complete until the 15M run has density, projection, guards, and a
reproducible panel artifact; “density skipped on OOM” is not a passing result.

### P0.7 — “5% hold” is whole-teacher distillation, not sparse anchoring

**Confidence: confirmed. Impact: invalidates the planned growth mechanism.**

The file-teacher loader at `core.py:376-421` requires coordinates for every row
from `0` through `n_train-1`. The main hold branch at `core.py:927-941` samples
random indices from **all** training rows on every step. In A5, the encoder was
also pretrained for two epochs on the full teacher.

`anchor_hold_fraction: 0.05` therefore means “draw an extra anchor batch whose
size is 5% of the edge batch,” not “choose and hold a fixed 5% landmark set.”
With 409 anchor draws per active step and 366k active steps on 2M rows, an
average row is sampled about 75 times. Virtually every row participates.

Consequences:

- A5 measured full-layout teacher distillation, not a 5% sparse hold.
- The conclusion that the cuML teacher transfers its purity signature is
  unsurprising because the entire teacher is used.
- The planned 8M-v1→25M-v2 self-growth cannot run: an 8M teacher fails the
  current 25M full-coverage requirement, and the sampler cannot restrict itself
  to shared old-row IDs.

Required follow-up:

- Introduce explicit `anchor_ids` and matching `anchor_targets`; permit a
  teacher file to cover a strict subset.
- Separate three distinct operations in config: full-teacher initialization,
  sparse-landmark initialization, and sparse ongoing hold.
- Persist the landmark ID list, source-map hash, selection seed, and coordinate
  normalization.
- Test that new-only rows are never indexed into teacher targets and that a
  sparse teacher works when `n_train` is larger than the teacher's universe.
- Demonstrate 2M→4M sparse self-growth before committing to 8M→25M.

### P0.8 — The balanced 50M MiniLM data and 150M graph do not share node IDs

**Confidence: confirmed from artifact manifests and loader code. Impact: severe
silent corruption if the current prefix-filter path is used.**

The 150M graph node order is:

```text
[fineweb 0:50M | redpajama 0:50M | pile 0:50M]
```

`gsv:/data/latent-basemap/minilm_prep.py:51-67` materializes a requested total
`N` as:

```text
[fineweb 0:N/3 | redpajama 0:N/3 | pile 0:N/3]
```

For `N=50M`, these are not the same IDs. Meanwhile
`core.py:223-233` filters a larger graph with `source < n_train` and
`target < n_train`, implicitly assuming the training data is a prefix of the
graph universe. On the 150M graph, IDs below 50M are only FineWeb. Applying
those endpoints to a balanced 50M matrix silently connects unrelated rows in
the RedPajama and Pile sections.

The July “edge ordering passed” test correctly validates the full 150M order
and the separately-built aligned 15M/30M assets. It does not validate a balanced
50M compact matrix against a prefix of the 150M graph.

Safe options:

1. Use the graph's literal first 50M rows and call the rung FineWeb-only.
2. Build and validate an explicit global-ID→compact-ID remap for the three
   disjoint 16.67M blocks; recognize that induced filtering drops neighbours
   outside the selected blocks.
3. Preferably, build a graph for the exact balanced 50M matrix.

The existing aligned 30M graph (`10M` per corpus) is a safer intermediate rung
than an unvalidated 50M remap.

Required code hardening:

- Every graph must carry a node-manifest hash or an explicit node-ID array.
- Reject `n_nodes != len(X)` unless an explicit mapping is supplied.
- Validate `0 <= source,target < n_nodes`; the current `< n_train` mask lets
  ANN sentinel `-1` pass, producing last-row negative indexing on NumPy-backed
  paths or an index error on device-backed paths.
- Validate sampled edge endpoint cosine against random pairs for every new
  graph/data combination, not just the source graph.

### P0.9 — The legacy host path ignores weighted edge sampling

**Confidence: confirmed. Impact: invalidates the intended host/hybrid quality A/B.**

The frozen nomn recipe sets `weighted_edge_sampling: true`. Device and hybrid
samplers use the fuzzy-weight CDF. The legacy fallback constructed at
`core.py:292-299` uses `EdgeListBalancedIterator`, whose constructor has no
weighted-sampling argument and whose epoch iterator uniformly permutes every
edge (`edge_list_dataset.py:364-370`). Weights affect labels only in probability
target mode; the frozen recipe uses binary targets.

Therefore:

- the completed 15M host run trained with uniform sampling over fuzzy edges;
- the current hybrid run trains with weighted-with-replacement sampling;
- their difference is not “sampler implementation only” and cannot establish
  equivalence of the hybrid path;
- the Phase B log's description of a host-side CDF on the legacy path is
  inaccurate.

The dedicated 2M resident-versus-hybrid configs do use weighted sampling on
both arms and are the appropriate basic comparison. One pair can detect a
large regression, but it is not equivalence evidence without declared margins
and replication, especially because two hybrid producer threads make batch
order non-deterministic.

Required follow-up:

- Either implement weighted sampling in the legacy iterator or label all
  legacy results `uniform-edge-sampling`.
- Unit-test sampled edge frequencies against a toy nonuniform weight vector for
  every sampler class.
- Pre-register equivalence margins for panel metrics and run at least three
  replicate pairs or replay a persisted sequence of sampled edge IDs.
- Replace the full int64 epoch permutation and Python tuple list in the host
  path with bounded vectorized sampling; both are major performance costs.

### P0.10 — The live job control allowed overlapping, contending GPU work

**Confidence: directly observed. Impact: current performance evidence is not
clean and unattended runs can race/OOM.**

At 2026-07-13 21:57 UTC, the GPU simultaneously held:

- the 15M hybrid trainer (about 12.6 GB VRAM),
- a host-15M scorer (about 9.1 GB),
- the 2M resident A/B trainer (about 8.1 GB), and
- the Latent Scope service (about 0.7 GB).

The GPU reported 98% utilization and 30.6/32.6 GB used, while
`coordination/gpu-basemap.json` listed only the 15M hybrid job. Two independent
completion watchers reacted to the same host PID; one launched scoring/A/B work
while another scorer and the hybrid trainer were already active. A duplicate
scoring attempt left a traceback fragment in `ab_orch.log`.

No process was altered during this review, but the consequences for evidence
are immediate:

- current throughput and ETA comparisons are confounded by co-tenancy;
- scoring and training can OOM one another;
- a nominally sequential A/B can overlap another arm;
- the coordination file is not a complete record of GPU consumers.

Required follow-up:

- Replace independent shell watchers with one idempotent run controller.
- Acquire an atomic lease/lock before every GPU launch and register all child
  processes, including scorers and services.
- Make dependency completion idempotent so two watchers cannot launch the same
  successor.
- Record co-runners, free VRAM, GPU utilization, power, and controller ID in
  each run manifest.
- Rerun performance comparisons in an isolated window. Quality artifacts may
  still be inspectable, but do not use the current wall rates as B1 evidence.

## Research-design findings

### R1 — The program skipped its own method-selection gate

The earlier plan states that NUMAP/generalizable spectral UMAP and aUMAP-style
out-of-sample baselines, plus honest reporting, gate additional scale compute.
There is no NUMAP/aUMAP implementation, config, or result in
`latent-basemap`; only the Grassmann metric landed.

This matters more now that the nominal parametric UMAP objective is incorrect.
Scaling proves that the infrastructure can train a large neural graph layout;
it does not prove that this is the best reusable projector.

Before resuming headline scaling, compare at 200k and 2M:

- corrected parametric UMAP;
- the legacy graph-layout kernel for continuity with existing work;
- NUMAP/Sep-SpectralNet if practical;
- aUMAP or a strong kNN-regressor out-of-sample projection baseline;
- cuML/umap-learn transductive reference plus a separately reported projector.

Report transductive fidelity, held-out projection, coarse/global structure,
stability, inference throughput, model size, and training cost. Do not place
transductive and out-of-sample scores in the same table cell.

### R2 — “Global structure” is not directly measured by panel v2

Panel v2's ffr is local containment, density is local-radius correlation,
purity measures regional cohesion, and projection is out-of-sample local
placement. None directly checks whether continents have the right relative
arrangement or adjacency. A map can preserve all four while folding,
permuting, or incorrectly separating coarse regions.

Purity ratio also needs calibration. Values above one already occur (for
example A3 nomn seed 42 at k=256), which can mean the 2D map separates frozen
centroid labels more strongly than the source space rather than faithfully
reproducing its geometry.

Restore a small, scale-cheap global family:

- kNN recall of frozen region centroids or a centroid-adjacency graph;
- coarse triplet-order accuracy between region centroids;
- stratified Spearman distance correlation;
- the existing Grassmann score on a fixed subsample;
- per-region rather than only aggregate distortion.

Report purity's high-D numerator and map numerator in addition to their ratio.
Keep the multi-fraction ffr curve; a single 0.1% window becomes 150k candidates
at 150M and is too coarse to stand alone. Interpret a flat ffr as “the
percentile rank of true neighbours stays stable,” not as unchanged point-level
resolution.

### R3 — Stability uses a stricter and inconsistent spatial scale

The program correctly retired exact recall@10 as the primary scale metric, but
cross-seed stability still uses exact 10-neighbour overlap. At 8M, that measures
subpixel identity while the fidelity claim is intentionally evaluated at a
0.1%-of-corpus scale.

Keep exact top-10 overlap as a diagnostic, but base product stability on:

- fixed-fraction or display-resolution neighbourhood overlap;
- aligned per-point drift normalized by local map radius;
- frozen centroid adjacency and centroid drift;
- sparse landmark error for the actual anchored-growth subset.

### R4 — The nomn/mn4 experiment is a product-recipe comparison, not a
mid-near causal ablation

The 8M A3 configs differ in two coupled ways:

| Setting | nomn | mn4 |
| --- | --- | --- |
| Mid-near term | off | on, scale 4 |
| Weighted edge sampling | on | off |

The product choice may still be reasonable: nomn wins purity while mn4 wins
density. But statements that mid-near itself causes the local/global tradeoff
are confounded by the edge distribution. A 2x2
`mid-near on/off × weighted on/off` experiment at 200k or 2M is sufficient to
separate these effects. Revisit the experiment after the kernel correction.

### R5 — Seed rules are stronger on paper than in the decisions

G6 says any go/no-go number needs three seeds, with a two-seed exception only
for runs over 12 GPU-hours. A3 attempted to comply, but A4 3D, A5 hold, the
MiniLM rung gates, and the initial sampler comparison use one run or one pair.

Either comply or revise G6 into a cost-aware policy. A practical policy would
use three seeds for method/recipe claims, one exploratory run for engineering
fail-fast, and two expensive runs with confidence intervals for scale claims.
The status “provisional” should be attached automatically when the requirement
is not met.

### R6 — The MiniLM passport's PCA statistic is wrong

`gsv:/data/latent-basemap/track1/minilm_passport.json` records
`top2_pc_var: 0.2977`, and the Phase B log interprets it as much stronger
dominant axes than Jina's 4.7%. The artifact does not identify the generating
script or exact row IDs. A direct centered covariance calculation on a 201k
balanced sample from the materialized 15M substrate gives:

| Statistic | Recomputed value |
| --- | ---: |
| Top-1 explained variance | 2.49% |
| Top-2 explained variance | **4.53%** |
| Top-10 explained variance | 16.06% |
| Norm of the sample mean | 0.1481 |

The recorded random cosine 0.0216 is consistent with the squared mean norm and
appears sound. The claim that MiniLM has unusually strong top-two axes does not.
Check the passport formula/unit and move passport generation into a tested,
versioned script before using it to predict stability.

### R7 — The Jina prompt mismatch is a science-transfer risk, not only a
publishing detail

The training corpora are prompt-free, while Latent Scope's Jina provider applies
`"Document: "`. The recorded prompted/unprompted cosine range is 0.73–0.94,
which is too large to assume recipe, topology, projection, and stability are
unchanged. The plan correctly blocks production publishing, but asserts that
the scientific conclusions transfer without an experiment.

Before a 25M prompt-free atlas consumes substantial compute, run a 200k paired
test using the same text rows embedded both ways. Measure high-D neighbour
overlap, centroid correspondence, corrected-kernel recipe ranking, and
cross-prompt projection. If transfer is weak, defer the flagship and re-embed
first. MiniLM scale engineering can continue independently after its own P0
gates.

### R8 — Approximate graph quality needs a substrate-specific check

The 15M fuzzy graph was accepted because it used the same pynndescent/fuzzy
method as Jina. Method identity does not guarantee neighbour recall across a
new embedding distribution and a much larger `N`. Sample nodes from each
corpus block, compute exact neighbours against manageable shards or a trusted
index, and report ANN recall/edge precision plus endpoint-cosine distributions.
Do this before attributing map changes to substrate or scale.

### R9 — The MiniLM query set is useful, but should be labeled as a tail probe

Queries come from rows immediately after the first 50M in each corpus while
training uses head rows. That guarantees exclusion, but shard order may encode
time/source differences. Keep this as a valuable distribution-shift probe and
add an IID held-out set drawn from the same head universe before graph
materialization. Report the two separately.

### R10 — Atlas stability needs a product contract, not only another metric

The current evidence says independently trained maps are not spatially stable,
the external teacher is unsuitable, and the proposed sparse self-growth path is
not implemented. That leaves the defining “consistent address” promise without
a tested maintenance mechanism.

Specify the contract before optimizing another stability scalar. A practical
first contract could be: an atlas version is immutable; all new data projects
into that frozen model; a replacement atlas is a breaking version with a
published landmark correspondence and drift report. Sparse self-growth can
later enable compatible minor versions if it passes explicit landmark and
new-row quality gates. This makes the current seed instability manageable
without pretending independent retrains share coordinates.

## Performance and scale improvements

The first four items dominate all lower-level tuning.

### 1. Stop at the effective update horizon

This is the largest immediate speedup: about 5.6x for current 8M/15M configs
and 10x for E1, with identical final weights under the current scheduler.

### 2. Elide disabled loss branches

Skip correlation when its weight is zero; skip anchor and mid-near setup when
disabled. After correctness is restored, profile the real trainer rather than
`profile_pipeline.py` approximations that omit active branches.

### 3. Do not build a 2.25B-edge CDF for uniform weights

The 150M graph's weights are not zero as stated in the Phase B log. Inspection
of the artifact shows constant float32 weights of `1/15 = 0.06666667`.
Weighted sampling from a constant vector is exactly uniform sampling, so the
150M config should set `weighted_edge_sampling: false` and avoid loading the
9 GB weight array or building a float64 CDF.

The current host CDF construction converts weights to an 18 GB float64 array,
creates another 18 GB cumulative array, and normalization may allocate another
18 GB array. Combined with 18 GB of edge IDs and a 57.6 GB int8 feature matrix,
that is unsafe on a 128 GB host. For genuinely nonuniform graphs, use an
in-place or hierarchical/alias sampler backed by explicit `.npy` memmaps.

The device-resident fit estimate is also incomplete below the 400M-edge
per-batch threshold. Weighted `DeviceEdgeSampler.__iter__()` allocates a full
float64 random vector and a full int64 sampled-index vector, another 16 bytes
per edge. At 149M edges that is about 2.4 GB beyond the reported persistent
footprint. Prefer per-batch weighted draws at all large sizes or include these
transients in admission control.

### 4. Replace `.npz` scale artifacts with true memmaps

The 150M `.npz` contains three 9 GB logical arrays. Compressed `.npz` members
cannot be memory-mapped; NumPy decompresses each accessed member into RAM.
Store `sources.npy`, `targets.npy`, and optional `weights.npy` separately, with
a small JSON manifest and hashes. The same representation also avoids opaque
load-time memory spikes.

### 5. Make shard ordering deterministic and slices vectorized

`basemap/data_loader.py:14-17` uses unsorted `glob.glob`, so row identity can
change across filesystems. Sort paths and persist the exact ordered manifest.
Its slice path at lines 101-113 loops one Python row at a time; both transform
and device upload use slices. Implement cross-shard block copies so a million
row slice performs one operation per touched shard, not one million operations.

### 6. Reduce trainer launch and forward overhead

After the P0 fixes are benchmarked:

- concatenate source and destination features, run one `2*batch` forward, then
  split outputs;
- evaluate `torch.compile` or CUDA graphs for the fixed-shape main step;
- preallocate target/index buffers and overlap H2D copies with compute;
- use one deterministic producer for equivalence tests and multiple producers
  only for throughput runs.

These optimizations must be measured after correlation is removed and the loop
terminates correctly; otherwise profiler results describe work that should not
exist.

### 7. Stream transforms and persistence

`ParametricUMAP.transform()` retains all output chunks and then concatenates a
second full array. At 150M, stream into a preallocated memmap or directly into
Parquet row groups. Avoid an identity int64 `ls_index` column when the manifest
already declares positional identity; it costs 1.2 GB at 150M. If IDs are not
identity, retain them because correctness is more important than the space.

### 8. Report meaningful throughput

The runner reports `n_train * n_epochs / train_time` as samples/sec. Edge SGD
processes two feature endpoints per batch, plus optional anchor/mid-near
forwards, and may stop before an epoch. Record:

- active optimizer updates/sec;
- edge pairs/sec and feature rows/sec;
- positive/negative samples/sec;
- GPU utilization, power, VRAM, host RSS, and H2D bandwidth;
- time in sampling, gather/copy, forward, loss, backward, and evaluation;
- co-running GPU PIDs.

### 9. Fix scale diagnostics before relying on collapse guards

`basemap.eval.collapse_index()` uses FAISS low-D squared distances despite the
same module documenting catastrophic cancellation for near-duplicate 2D
coordinates. Use direct per-coordinate differences on sampled anchors (or a
float64 spatial tree) and calibrate thresholds as a function of `N`.

## Claims ledger after this review

| Existing claim | Status | Safe interpretation now |
| --- | --- | --- |
| “The trainer implements parametric UMAP” | **Incorrect** | It implements a useful legacy neural graph-layout loss with an Lp distance term. |
| “Fixed-fraction fidelity is flat from 200k to 8M” | **Supported for seed-42 legacy maps** | Correct E3 values support it; A3 did not replicate ffr across three seeds. |
| “nomn is the frozen product recipe” | **Likely, provisional** | Purity strongly supports nomn under the legacy kernel; corrected A3 ffr and corrected-kernel rebaseline are required. |
| “Mid-near trades local fidelity for density” | **Confounded** | A3 also switches weighted edge sampling. |
| “2M compute saturates around 10 epochs / 3.6M steps” | **Needs correction** | The active-update ladder saturates around 366k versus 732k updates; 90% of loop work was zero-LR. |
| “h2048×3 beats depth” | **Legacy-kernel evidence only** | Recheck the winning width after correcting the objective; deeper residual blocks also lack normalization. |
| “3D is not worth it” | **Provisional** | One legacy-kernel seed gave only +6.5%, below a large threshold. |
| “5% teacher hold was tested” | **Incorrect** | Full-teacher initialization and repeated all-row distillation were tested. |
| “Host and hybrid 15M are sampler-equivalent” | **Incorrect** | Host is uniform-edge; hybrid is fuzzy-weighted, and current performance is co-tenant. |
| “MiniLM has 29.8% variance in its first two PCs” | **Incorrect** | Recomputed top-two variance is about 4.53%. |
| “Gate B has a scalable panel” | **Not yet** | Current scorer cannot complete canonical density/projection at 50M/150M. |
| “The balanced 50M rung can slice the 150M graph” | **Incorrect without remapping/rebuild** | Their node orders differ. |
| “Prompt choice does not change the science” | **Untested** | Production is correctly blocked; transfer of recipe/topology needs a paired pilot. |

## Recommended follow-up program

### Phase 0 — Correctness freeze and artifact repair (mostly CPU; 1–3 days)

- [ ] Add legacy/correct UMAP kernel modes and numerical tests.
- [ ] Stop training at the schedule horizon; add effective-step accounting.
- [ ] Skip zero-weight correlation and test the non-finite case.
- [ ] Implement weighted semantics consistently or explicitly reject the
      legacy host path for frozen-recipe runs.
- [ ] Check in panel v2 with formula-versioned outputs.
- [ ] Rescore all six A3 maps with correct ffr.
- [ ] Add explicit sparse anchor IDs and subset-teacher tests.
- [ ] Add graph node manifests, endpoint bounds, and row-order hashes.
- [ ] Replace duplicate watchers with an atomic, idempotent GPU controller.
- [ ] Correct the MiniLM passport and the July claims ledger.

**Exit gate:** all new unit tests pass; a toy graph produces the same canonical
score in the runner and standalone evaluator; planned loop steps equal
positive-LR optimizer steps; every graph/data pair validates by manifest.

### Phase 1 — Small scientific rebaseline (about 1–2 isolated GPU days)

- [ ] Run legacy versus corrected kernel at 200k, three seeds, identical data
      and edge artifacts.
- [ ] Run corrected parametric UMAP against NUMAP/aUMAP-style OOS baselines and
      the transductive cuML/umap-learn reference.
- [ ] Confirm the winner once at 2M with the complete panel.
- [ ] Run the 2x2 mid-near/weighted-edge ablation at 200k or 2M.
- [ ] Run a sparse 2M→4M self-growth pilot using explicit landmark IDs.
- [ ] Run the 200k prompted/unprompted Jina transfer pilot.

**Exit gate:** the chosen method wins or has a clearly justified product
advantage on held-out projection, coarse/global structure, stability, and
inference cost. Three-seed uncertainty is recorded for method and recipe
decisions.

### Phase 2 — Scale-path validation (30M is the recommended next rung)

- [ ] Implement a bounded-memory panel and validate it exactly at 2M.
- [ ] Complete an isolated resident-versus-hybrid equivalence test with declared
      margins.
- [ ] Evaluate int8 training against **original fp32 geometry**, not against a
      quantized high-D reference that would hide distortion.
- [ ] Use the aligned 30M MiniLM artifact or build an exact 50M graph/data pair;
      do not prefix-filter the balanced 50M matrix against the 150M graph.
- [ ] Disable weighted CDF construction for the constant-weight 150M graph.
- [ ] Measure isolated throughput after zero-LR work and disabled correlation
      are removed.

**Exit gate:** one >15M run has validated node identity, a complete canonical
panel including projection and density, clean resource telemetry, and no
metric omitted because of OOM.

### Phase 3 — Resume headline scale and flagship work

- [ ] Run 50M only after its graph/data mapping is explicit and validated.
- [ ] Run 150M only after the scorer, host-memory plan, uniform sampler, and
      controller pass at the prior rung.
- [ ] Phrase the 150M result as a uniform-k15 scale proof, not a fuzzy-recipe
      continuation, unless the delta experiment supports that translation.
- [ ] Train the 25M Jina atlas only on the prompt convention intended for
      production, or explicitly publish it as a research-only prompt-free map.
- [ ] Attempt 8M→25M growth only after sparse self-growth succeeds at 2M→4M.

## Immediate decision guidance

Continue now:

- repository evaluator/trainer corrections;
- corrected rescoring of persisted maps;
- small baseline, prompt-transfer, and sparse-anchor pilots;
- bounded-memory scorer and graph-manifest work.

Do not use for a go/no-go decision yet:

- current 15M host-versus-hybrid wall-time or quality delta;
- the A3 `ffr` seed mean;
- reported 2.83M/3.65M effective-step counts;
- the A5 result as evidence about 5% anchors;
- the MiniLM top-two PCA statistic;
- a balanced 50M run using a prefix of the 150M graph.

Hold until the Phase 0/1 exits pass:

- new 50M and 150M headline runs;
- publication claims using “parametric UMAP” for existing checkpoints;
- the 25M Jina production atlas;
- Phase D sparse anchored growth.

The best-case outcome of this reset is not merely avoiding bad scale runs. It
will produce a much faster trainer, a single reproducible panel, an honest
method comparison, and a growth mechanism that actually matches the product
goal. Those are the pieces needed for a 150M result to be scientifically useful
rather than only technically impressive.
