# Basemap R0.1 + R1 overnight review — 2026-07-14

**Review window:** `latent-basemap` commits `cf67490` through `97dc243`, the
R0.1/R1 plan and topic/process logs in `latent-labs`, checked-in R1 evidence,
saved run artifacts, and the live R1 ablation as observed around 12:00 UTC.

**Purpose:** implementation guidance for the agent continuing the correctness
reset. This is a review and prioritization document, not an edit to the
historical research record.

## Bottom line

The overnight work is a strong implementation advance, but **R0.1 is not yet
closed and the R1 kernel decision should be labeled strong provisional
evidence, not final**.

The most important conclusions are:

1. The standard-UMAP zero-distance gradient defect is fixed correctly. The
   committed suite passes CPU-only: **89 passed, 1 CUDA-only skip**; the focused
   R0.1 suite is **46 passed, 1 CUDA-only skip**.
2. Several R0.1 exit criteria are still represented by optional helpers or
   incomplete tests rather than enforced production contracts. In particular,
   the R1 fuzzy graphs have no manifests, the scalable complete-panel scorer
   bypasses the canonical projection implementation, and GPU scoring bypassed
   the controller.
3. The live 2x2 ablation is misconfigured for its stated question. It claims
   the historical `mn4` level but runs `mn_weight_scale=1.0`; historical A3
   `mn4` used `4.0`. Preserve the results as a scale-1 pilot, but do not use its
   mid-near effect to unconfound A3.
4. The R1 kernel runs themselves are likely salvageable. Do **not** reflexively
   retrain them. Verify and fingerprint the exact graph/data assets, fix the
   panel/provenance path, and rescore the existing coordinates/checkpoints.
5. Under the registered priority `purity >= FFR > density`, the current results
   do make `legacy_lp` the likely choice. What is not yet justified is the
   strength of the log language: full-panel axes were evaluated only for seed
   42, the held-out query sets contain duplicates, the cuML reference and
   uncertainty/runtime requirements are absent, and the scalable scorer ran
   from uncommitted code without recording its own provenance.

Operationally: let the already-running user-owned job finish unless the owner
chooses otherwise, but **do not start the prompt, self-growth, 8M bridge, or
Phase B/C/D work until the blocking corrections below are closed**.

## What is solid and should be retained

### Kernel safety

`ParametricUMAP._low_dim_qs` now keeps the singular power in fp32, clamps only
the power input, and selects an exact zero radial term when `r2 == 0`
(`core.py:161-185`). This preserves `q(0)=1`, gives a zero finite gradient at
equality for `b=0.895060879`, and leaves small nonzero radii on the intended
`r^(2b)` curve. The new value, gradient, and end-to-end self-edge tests pass.

This part of P0-A is correctly implemented. Do not revert it while repairing
the trainer accounting around it.

### Run accounting persistence and early stopping

The trainer now separates attempted batches, successful optimizer steps,
positive-LR steps, scheduler steps, non-finite skips, and AMP skips; the runner
persists the block to both `results.json` and the run manifest. R1 runs stop at
the declared scheduler horizon instead of spending most of their loop at zero
LR. The saved R1 accounting is sufficiently detailed to audit each run.

The remaining schedule bugs below do not invalidate the R1 runs, because those
runs use an explicit positive horizon (`500000`) and the same schedule version
in every arm. They do invalidate the claim that P0-B is generally closed.

### Real 2M panel validation

`experiments/golden/golden_2m.json` is a real 2M artifact, not a toy mislabeled
as 2M. It compares the streamed panel with a separate fp64 tiled reference on
the same anchors and records peak memory. The aggregate metrics agree to their
stored precision and the declared tolerances pass.

This is valuable validation. Its scope should be described accurately: it
validates FFR, recall@k, and density on this substrate/configuration. It does not
yet validate purity or projection in the golden gate, and `delta=0` is equality
after metric rounding, not proof that every neighbor ID is identical.

### Lease lifetime

The active R1 process holds the filesystem lease:

```text
PID 3363745 FLOCK /data/latent-basemap/.gpu_lease
```

The inherited-FD controller design is also sound for protecting an orphaned GPU
child after controller death. Cross-process exclusion, chain stop, missing
output, final-manifest, and co-tenant resource tests pass.

### R1 kernel signal

The 200k three-seed FFR result is unusually stable and is not a sampling fluke:

| variant | FFR mean | FFR sd | density mean | density sd |
| --- | ---: | ---: | ---: | ---: |
| legacy `a=b=1` | 0.6468 | 0.0002 | 0.3674 | 0.0538 |
| UMAP `a=b=1` | 0.4919 | 0.0025 | 0.4464 | 0.0115 |
| UMAP standard curve | 0.5535 | 0.0007 | 0.4393 | 0.0114 |

The paired legacy-minus-standard-curve FFR differences are
`[+0.0938, +0.0938, +0.0924]`. The density effect is much noisier:
`[-0.1407, -0.0541, -0.0209]`. Thus the 200k conclusion should be “legacy has a
robust neighborhood advantage; UMAP has a directionally consistent but
seed-variable density advantage,” not a generic claim that all axes are
equally certain.

At 2M seed 42, the standard curve reaches FFR parity with legacy
(`0.6278` versus `0.6307`) and has much higher density (`0.6864` versus
`0.4530`). The seed-42 full-panel rescore then favors legacy on purity and
neural projection. That is coherent and important evidence; it just needs the
missing uncertainty, baselines, and provenance before becoming a frozen method
decision.

## Exit-gate status by package

| package | status | review finding |
| --- | --- | --- |
| P0-A kernel safety | **mostly pass** | Kernel fix and regressions are good. The finite-gradient fallback has broken consecutive-failure accounting and conflates AMP overflow with model-gradient failure. |
| P0-B schedule/accounting | **not pass** | Explicit-horizon R1 runs are comparable, but the default horizon still executes almost entirely at LR=0; warmup yields only 499,999 positive-LR updates for a “500k active-update” run; AMP skips are mislabeled. |
| P0-C canonical panel | **partial** | Core transductive metrics and 2M golden are useful. Scalable projection is a second implementation, ID validation is wrong in two directions, provenance is incomplete, and exactness is overstated. |
| P0-D controller | **partial** | Lease lifetime works. Stale outputs can be certified, the co-tenant allowlist is fail-open in R1 launchers, scoring bypasses the controller, and coordination state is stale. |
| P0-E graph identity | **not pass** | Manifest validation is optional, every R1 fuzzy graph lacks a manifest, prefix validation is a no-op, and graph content/endpoint-cosine provenance is absent. |
| P0-F durable evidence | **partial** | The deterministic passport exists. The clean canonical A3 regeneration is explicitly deferred, and the passport itself records `code_dirty=true`; this contradicts the closure claim. |

Overall: **R0.1 must be reopened in status, with a short correction tranche.**

## Blocking corrections, in implementation order

### P0-1 — correct and relabel the live 2x2 ablation

#### Finding

`experiments/run_r1_ablation.py` describes the on level as “mn4, weight 4,”
but `build_cfg` changes only `train.midnear_enabled` and
`train.weighted_edge_sampling`. The base config has:

```yaml
mn_weight_scale: 1.0
```

The saved live arm `r1_abl_mn1_ws0_s42.../config.yaml` also has `1.0`.
Historical A3 `jina_en_8m_track1_a3_mn4_s{43,44}.yaml` and the seed-42 `mn4`
run have:

```yaml
midnear_enabled: true
mn_weight_scale: 4.0
weighted_edge_sampling: false
```

Therefore the live run cannot estimate the historical A3 mid-near factor.

#### Preserve what is useful

Do not delete the current artifacts. Relabel the on cells as `mn_scale1`, not
`mn4`. The two completed off cells are valid factorial corners. At the review
snapshot they already show a large seed-42 weighting effect with mid-near off:

| cell | FFR | recall@10 | density |
| --- | ---: | ---: | ---: |
| mid-near off, uniform | 0.5815 | 0.09643 | 0.2892 |
| mid-near off, weighted | 0.6473 | 0.18520 | 0.3125 |
| weighted minus uniform | **+0.0658** | **+0.08877** | **+0.0233** |

This already establishes that weighted sampling was a material A3 confounder
at 200k under legacy. It does not yet isolate the historical `mn4` effect.

#### Correct implementation

1. Add `train.mn_weight_scale = 4.0 if mn else 1.0` to the intended A3 2x2.
2. Put the scale in the cell tag, saved summary, assertion, and printed preflight
   (`mn0_s1_ws0`, `mn1_s4_ws0`, etc.). Never let `midnear_enabled=true` stand in
   for an unstamped dose.
3. Add resume/cell selection so the valid off cells can be reused and only the
   two scale-4 on cells need to run.
4. Require all four metric cells before calculating effects. Remove expressions
   such as `(mean(...) or 0)`, which silently turn a missing metric into zero.
5. Report the factorial interaction as well as marginal effects:

   ```text
   interaction = (y_mn1_ws1 - y_mn1_ws0) - (y_mn0_ws1 - y_mn0_ws0)
   ```

6. Treat seed 42 as screening. A recipe decision needs replicated cells or at
   least replicated historical-corner and best-corner contrasts under the
   plan's three-seed rule.
7. Store actual run directory, config hash, panel formula/config, train
   accounting, and artifact hashes in the summary; current `run_dir` is always
   `null`.

#### Acceptance tests

- A config-construction test asserts all four exact tuples
  `(midnear_enabled, mn_weight_scale, weighted_edge_sampling)`.
- A missing metric/cell makes summary finalization fail rather than writing a
  numeric main effect.
- A synthetic 2x2 table verifies both main effects and interaction.

### P0-2 — make graph identity mandatory before accepting R1 evidence

#### Finding

The R1 configs use:

```text
/data/latent-basemap/jina-en-200k/edges_k50_fuzzy.npz
/data/latent-basemap/jina-en-2m/edges_k50_fuzzy.npz
```

Neither directory contains a graph manifest. Training scans two optional
manifest names and silently continues when neither exists
(`core.py:264-278`). Thus all R1 training occurred without the P0-E identity
gate that the plan says was required before launch.

The implementation also remains weaker than its comments:

- `validate_against_manifest(..., allow_prefix=True)` returns success for every
  shorter matrix without checking a prefix fingerprint (`graph_validation.py:71-72`).
- The 2,048-row sample hash detects a broad shuffle with high probability but
  does not prove that an arbitrary changed row/shard is unchanged. The test
  changes a 500-row matrix, where every row happens to be sampled.
- The manifest has no graph artifact/content hash, node namespace, ordered
  shard/sample-index manifest, metric, symmetrization, or weight semantics.
- Original endpoints are not universally validated before the prefix mask;
  invalid IDs can be silently removed in prefix mode.
- The real build/training path does not run or record the endpoint-cosine check.
- `build_testbed.py` creates manifests only for its uniform `edges_k*.npz`; the
  later fuzzy-edge artifact used by every R1 run receives none.

#### Correct implementation

1. Add an explicit `data.graph_manifest_path` to graph-backed configs and make
   it required. If a graph is supplied and its manifest is absent, malformed,
   or mismatched, fail before model initialization/GPU acquisition.
2. Create a `graph_manifest.v2` containing at least:
   - full graph artifact hash, byte size, edge count, endpoint bounds;
   - node namespace/order rule and `n_nodes`;
   - ordered data shards or materialized testbed file hashes, row ranges, dtype,
     dimensions, and loader convention;
   - `sample_indices.npy` hash for sampled testbeds;
   - `k`, metric, directed/symmetric status, fuzzy-weight construction and
     semantics;
   - builder commit/dirty status;
   - endpoint-cosine probe IDs/result/threshold;
   - explicit parent/prefix manifest hashes if prefixing is allowed.
3. Hash files in streaming chunks. The current “first 1 MiB” helper is a quick
   fingerprint, not an artifact content hash.
4. Validate every original source/target against `[0, n_nodes)` before any
   filtering.
5. Replace the unconditional prefix success with verification against a stored
   prefix identity. If that identity cannot be proven, refuse the prefix.
6. Propagate or regenerate the manifest when converting uniform kNN edges into
   fuzzy edges; bind the new graph hash and weight construction to the same node
   manifest.

#### Salvaging existing R1 training

Do not retrain merely because the manifest was absent at launch. First perform
a post-hoc verification of the exact frozen graph/data files used by the saved
run manifests:

1. hash the graph, data file, and sample-index file;
2. validate all endpoint bounds;
3. run a deterministic endpoint-cosine probe against the loaded data;
4. reconstruct the graph build lineage if available;
5. write and check in the v2 manifests plus a verification report.

If those checks pass and the assets have not changed since the runs, annotate
the R1 evidence as “post-hoc identity verified” and retain the checkpoints. If
any check fails or lineage is ambiguous, the affected training must be rerun.

#### Acceptance tests

- A graph-backed R1 config with no manifest fails in CPU preflight.
- A graph file changed without a manifest update fails.
- A data change outside the old 2,048 sampled rows fails.
- A same-length shuffle, wrong `sample_indices`, negative endpoint, and
  out-of-range endpoint each fail.
- A verified literal prefix passes; an equal-length balanced/remapped subset
  fails.
- The exact 200k and 2M R1 configs resolve manifests and pass preflight.

### P0-3 — finish schedule semantics and AMP accounting

#### Finding: default horizon is still a one-step scheduler

The cosine scheduler is constructed first with:

```python
total_steps = max(self.total_steps_estimate, 1)
```

Only afterward does the trainer derive `lr_horizon = planned_loop` when the
configured horizon is non-positive. The stats therefore report the derived
horizon, but the scheduler still anneals over one step.

An adversarial CPU run during this review produced:

```text
planned_loop_iters: 25
lr_horizon: 25
optimizer_steps_succeeded: 25
positive_lr_optimizer_steps: 1
final_lr: 0.0
stop_reason: lr_horizon
```

The existing test checks only that the reported `lr_horizon > 1`, so it passes
while 24 of 25 updates execute at zero LR.

#### Finding: “500k active updates” is actually 499,999

With `warmup_steps=200`, `LambdaLR` initializes update zero at LR zero. Every R1
run records:

```text
scheduler_steps: 500000
positive_lr_optimizer_steps: 499999
first_lr: 0.0
```

The arms remain matched, but the logs and launcher should not call this exactly
500k positive-LR updates.

#### Finding: AMP telemetry is mislabeled

Each R1 run records roughly 181-194 `nonfinite_gradient_skips` and exactly zero
`amp_overflow_skips`. The warnings recur about every few thousand updates,
which is consistent with GradScaler growth/overflow behavior. The gradient
guard intercepts those batches before `scaler.step`, classifying them as model
gradient failures, so the persisted counters do not mean what their names say.

The same variable tracks consecutive non-finite losses and gradients, but it is
reset immediately after every finite forward loss. Repeated finite-loss /
non-finite-gradient batches therefore print “1 consecutive” forever and can
never reach the intended abort threshold.

#### Correct implementation

1. Derive and validate the horizon **before** constructing the scheduler. Use
   that same value for the LR lambda, stop condition, ETA, and manifest.
2. Define the budget as `H` successful updates with a positive applied LR.
   A clean 0-based schedule is:
   - warmup update `u < W`: factor `(u + 1) / W`;
   - cosine update `W <= u < H`: evaluate before the zero endpoint;
   - stop after `H` successful positive-LR updates, without applying a zero-LR
     optimizer step.
3. Do not let AMP/non-finite skips shorten the update budget. If the epoch plan
   is exhausted before `H` successes, continue through a bounded retry policy or
   fail closed; never report `exhausted_plan` as a successful matched-budget run.
4. Separate `consecutive_nonfinite_losses` and
   `consecutive_nonfinite_gradients`. Add a maximum total skip fraction as well
   as a consecutive limit.
5. Under AMP, let the scaler's found-inf decision drive the overflow counter.
   Record true scaler overflows separately from non-AMP non-finite model
   gradients. Rate-limit per-batch warnings and retain aggregate counts.
6. Persist `lr_used_first`, `lr_used_last`, `next_lr`, attempted/successful
   updates, overflow skips, gradient skips, and whether the requested budget was
   fully satisfied.

#### Acceptance tests

- `total_steps_estimate=0` yields `planned_loop` positive-LR updates, not merely
  a reported planned-loop horizon.
- Warmup plus horizon yields exactly `H` successful positive-LR updates and no
  zero-LR optimizer update.
- A deterministic fake overflow does not advance schedule/budget and increments
  only the overflow counter.
- Repeated non-AMP bad gradients trigger the configured abort.
- A plan exhausted below the budget fails, rather than silently completing.
- Existing explicit-horizon R1 schedule compatibility is either demonstrated or
  the new behavior receives a new schedule version.

### P0-4 — unify the complete panel and fix its correctness contract

#### Finding: there are two projection implementations

`basemap.panel_v2.score_projection` materializes all query rows at once and, for
low-dimensional projection, uses the entire map as one corpus chunk. It is not
safe for 20k queries against a 2M map. The R1 scorer therefore introduced a
second tiled `_cross_topk` and computes projection outside `score_panel`.

The workaround is sensibly tiled, but it breaks the R0.1 promise that runner,
CLI, and decision scorer use one canonical implementation. The checked-in
`complete_*.json` files also retain only scalar leaves, discarding the panel
formula version, code commit/dirty state, centroid hashes, guards, alignment,
memory, and checkpoint/query provenance.

#### Finding: ID validation is wrong in both directions

Adversarial checks during this review found:

```text
coords with valid external IDs [10,11,12] and 3 rows -> rejected
coords with fractional IDs [0.2,1.2,2.2] -> accepted as [0,1,2]
both x_ids/z_ids fractional -> accepted as [0,1,2]
```

`load_coords` incorrectly assumes `max(id) < len(coords)`, so it cannot load a
valid subset written by the runner's ordinary train/test path. It also casts IDs
to int64 before validating integrality. The both-IDs branch of `align_x_to_z`
does the same.

`score_complete_panel.py` loads `z_ids` and then discards them when calling
`score_panel`, weakening the exact-alignment contract even for persisted runs.

#### Finding: high-D “exactness” is overstated

Overselect plus exact rerank is an improvement, and the 2M aggregate golden is
good evidence. It is not a proof of exact top-k:

- float32 norm expansion can move a true neighbor out of the candidate pool in
  either direction;
- reranking the surviving candidates cannot recover a dropped neighbor;
- `boundary_min_gap` compares the selected pool's k-th and k+1-th exact
  candidates, not the first globally unselected candidate, so it cannot certify
  overselect sufficiency;
- every R1 panel reports `boundary_min_gap=0.0`, but the guard does not affect
  pass/fail;
- the near-duplicate test checks only that all returned IDs lie somewhere among
  20 duplicates, not that the exact top-15 ID set matches a reference.

Until candidate recall is measured against direct fp64 top-k, label this path
`validated_approximate` rather than `exact`.

#### Finding: held-out query count and provenance are inaccurate

The complete scorer samples with replacement and never de-duplicates. Replaying
the checked-in seed/source protocol gives:

```text
200k evidence: 20,000 rows, 19,925 unique (75 duplicates)
2M evidence:   20,000 rows, 19,790 unique (210 duplicates)
```

The sets are disjoint from training, but the effective query counts are smaller
than logged. The checked-in evidence omits the source path/hash,
`sample_indices` hash, unique count, query coordinate/checkpoint hashes, panel
config, and scorer commit.

#### Correct implementation

1. Move tiled cross-query/corpus top-k into `panel_v2` and make both
   transductive and projection entry points use it. Delete the parallel metric
   implementation from `score_complete_panel.py` after migration.
2. For high-D cross-top-k, exact-rerank an overselected candidate set and report
   measured recall against a direct fp64 audit; otherwise label it approximate.
3. Validate ID dtype before casting. `load_coords` should validate
   nonnegative/unique/integral IDs without inventing a universe size; alignment
   against `X` supplies the actual universe later.
4. Pass `z_ids` through every scorer. Persist the chosen ID column, alignment
   result, and aligned ID hash.
5. Sample held-out IDs without replacement from the complement of train IDs.
   Assert `len(unique_ids) == n_holdout` and persist the IDs or a reproducible
   selection manifest.
6. Store the complete panel payload per run, plus source/sample/checkpoint/model
   hashes and a scorer/config digest. Do not flatten away the audit trail.
7. Extend the golden gate to cover purity and projection, a nontrivial external
   ID subset, duplicate/fractional IDs, and a 3D map.
8. Make guard scope explicit. `coords_finite=true` currently inspects only the
   first 4,096 rows; either scan all coordinates in chunks or label the result
   `coords_finite_sample` with its sample hash.

#### Acceptance tests

- Runner, CLI, and complete scorer produce identical projection metrics from
  the same arrays/config after removing telemetry.
- Valid offset subset IDs align; fractional IDs fail from Parquet and direct
  arrays; duplicate/negative/out-of-range IDs fail at the appropriate layer.
- A near-duplicate adversary compares exact neighbor IDs and radii to fp64.
- The 2M golden includes all decision axes and records its accuracy contract.
- Held-out selection has exactly 20,000 unique IDs and zero training overlap.

### P0-5 — finish fail-closed GPU execution

#### Finding: stale outputs can be certified as new success

The controller checks only `exit_code == 0` and whether declared output paths
exist after the command. A review test created a stale output, ran `true`, and
the controller wrote a successful done marker while the stale content remained
unchanged. This contradicts the controller docstring and the R0.1 stale-output
gate.

The done record also is not bound to `argv`, config, inputs, or output hashes.
Changing a job while reusing its marker can skip the new job.

#### Finding: R1 co-tenant allowlisting is fail-open

Both R1 launchers do:

```python
allowed = gpu_snapshot()["compute_pids"]
check_co_tenants(..., allowed_pids=allowed)
```

That tolerates every process present before launch, including an unknown
training process. It does not implement “allow the known viewer”; it snapshots
unknowns into the allowlist.

#### Finding: integration remains optional

- Kernel training and the ablation hold `GpuLease` in-process, which protects
  them from cooperating launchers, but they bypass `run_jobs` completion and
  controller manifests.
- `score_complete_panel.py` contains no lease/controller integration, and no R1
  controller manifests/done records exist under `/data/latent-basemap/r1_*`.
- Direct GPU entry points still run without refusing an absent lease.
- `latent-labs/coordination/gpu-basemap.json` still says `current: []`, was last
  updated on 2026-07-13, and does not reflect the active 9.9 GB R1 process.

#### Correct implementation

1. Bind every job to a canonical job-spec digest containing command, cwd,
   effective config, declared outputs, and relevant input/artifact hashes.
2. On completion, stream-hash full outputs and store their sizes/hashes in both
   final and done records. Skip only when the job-spec digest and output hashes
   still match.
3. Snapshot pre-existing outputs. Require a new/changed validated artifact, or
   require jobs to write temporary outputs and atomically rename them. An exit-0
   no-op over a stale file must fail.
4. Configure known background services explicitly by process identity
   (PID + start time + command or service identity) and memory budget. Never
   auto-allow every observed compute PID.
5. Route training, panel scoring, graph validation, benchmarks, and chains
   through one controller API. GPU entry points should call
   `require_active_lease()` and refuse direct launch unless an explicit unsafe
   diagnostic override is supplied.
6. Make the controller atomically update the shared coordination record, or
   retire that file and document the controller manifest as the sole source of
   truth. Do not keep a stale second scheduler state.
7. Remove `close_fds=False` when using `pass_fds`; it currently generates a
   warning in every controller lifecycle test.

#### Acceptance tests

- Stale output + exit-zero no-op fails and creates no done record.
- A changed argv/config cannot reuse an old done record.
- Mutating a completed output invalidates idempotent skip.
- Unknown PID with sufficient free VRAM still blocks; the explicit viewer
  identity passes within budget.
- Direct training/scoring without a lease fails before CUDA initialization.
- A real R1 smoke produces running/final/done manifests and live coordination.

### P0-6 — complete durable evidence and repair the status record

#### Finding

The P0-F README accurately admits that the clean canonical A3 regeneration is
deferred. Only the older machine-local output is checked in. That means the
R0.1 log cannot simultaneously claim P0-F and the overall gate are closed.

The deterministic MiniLM passport is useful and reproduces `0.0443`, but its
checked-in payload records `code_dirty=true`, and its “shard SHA” hashes only
the first 1 MiB. Regenerate it from a clean commit after switching to full
content or stable artifact hashes.

#### Correct implementation

1. Fix the canonical panel first; then regenerate A3 using the pinned scorer and
   check in `experiments/evidence/a3_rescore.json` with full provenance.
2. Regenerate the passport from a clean pushed commit and a fully identified
   data artifact.
3. Append, rather than rewrite, a topic/process-log correction that reopens
   R0.1 until these acceptance items pass.
4. After closure, record exact commits, test counts, graph manifests, controller
   manifests, scorer artifacts, and any post-hoc R1 asset verification.

## R1 interpretation and required follow-up

### Keep the kernel result, soften the decision

The appropriate current statement is:

> At 200k, legacy has a replicated, large FFR/recall advantage while UMAP has a
> noisier density advantage. At 2M seed 42, the standard UMAP curve reaches FFR
> parity and wins density, while the seed-42 purity and held-out projection
> panel favors legacy. Under the current `purity >= FFR > density` priority,
> legacy is the provisional selection pending clean canonical rescoring,
> full-panel seed uncertainty, the transductive reference, and the 8M bridge
> required for scale claims.

This is materially stronger and more accurate than either “the corrected UMAP
kernel obviously wins” or “legacy is now finally proven.”

### Do not retract the historical kernel mismatch as a defect

The topic log says the framing “we shipped the wrong kernel” is retracted as a
defect claim because legacy performs well. That conflates two questions:

1. **Correctness/attribution:** the code and research record said parametric
   UMAP while training a different Lp-radial objective. That mismatch was a real
   defect regardless of downstream quality.
2. **Model selection:** after naming both objectives correctly, legacy may be
   the better empirical choice for this semantic-atlas objective.

Correct the record to say the mismatch is fixed and legacy is now being chosen
intentionally as a custom objective. Do not call legacy runs standard
parametric UMAP, and do not erase the original attribution error.

Also replace “density layout scrambles semantic neighborhoods” with the measured
purity ratios and uncertainty. The current evidence shows lower centroid-label
purity for UMAP on seed 42; “scrambles” implies a broader semantic failure that
was not tested.

### Fill the registered decision panel without retraining first

The plan requires three-seed uncertainty for a method/recipe decision, runtime
and inference cost, and a transductive cuML/umap-learn reference. Current
complete-panel files score only the seed-42 representatives and include none of
those remaining requirements.

After fixing the scorer:

1. Rescore all nine existing 200k kernel maps on the complete canonical panel.
2. Rescore the three existing 2M seed-42 maps. One 2M seed is consistent with
   the minimum confirmation rung, but label scale uncertainty accordingly.
3. Score the frozen 200k/2M cuML or umap-learn coordinate references with the
   same panel/config.
4. Report paired per-seed deltas, mean, sd/range, and an uncertainty interval or
   bootstrap over anchors that does not pretend anchors replace training seeds.
5. Extract/measure training wall time, transform throughput, checkpoint size,
   and held-out inference throughput. Measure kNN-regressor index/query cost
   separately rather than treating it as free.
6. Apply the pre-registered rule only after the complete table exists.

The complete scorer runs began from uncommitted code and the fixes were
committed during/just after scoring (`2c275ad`, `d1a64c2`). Rerunning these
scores is cheap (seconds at 200k, about three minutes total in the current 2M
evidence) and removes that provenance ambiguity.

### The 8M bridge is still required for scale claims

The 2M result is enough to motivate a provisional kernel choice. It is not the
registered replacement for the historical unmatched 200k-to-8M scaling claim.
Do not restore “FFR is flat with scale,” resume the 30M rung, or generalize the
kernel ordering to atlas scale until the matched-budget 8M bridge is complete
under the corrected graph/panel/controller contracts.

## Performance work with immediate payoff

These are secondary to correctness but should be folded into the scorer repair
because the measured wins are large.

### Tune panel corpus chunks from evidence, not the current default

The runner's 2M panel uses `corpus_chunk=2,000,000` and takes about
`450 seconds` per map at roughly `16.24 GiB` peak allocation. The complete
scorer sets `corpus_chunk=500,000`; its **entire** per-map workload—including
purity, projection, kNN regression, and floor—is only `62.8-63.6 seconds` in the
checked evidence.

The workloads are not identical, so treat this as a strong benchmark lead, not
an exact 7x attribution. Run a controlled 2M chunk sweep (for example 125k,
250k, 500k, 1M, 2M), record wall/VRAM, and make the best bounded value the
device-aware default.

### Cache map-independent reference work

Across kernel seeds/maps, the following are identical and should be computed
once under a content-addressed key:

- high-D anchor neighbors and density radii;
- high-D held-out query neighbors;
- frozen centroid labels;
- held-out ID complement/selection.

`score_complete_panel.py` currently recomputes high-D truth multiple times per
map and recomputes centroid labels for every map. Build a `PanelReferenceCache`
keyed by data hash, IDs, anchor/query hash, metric convention, centroid hash,
and panel formula version. Keep low-D work map-specific.

### Fuse density with the existing neighbor pass

`_self_knn` already computes exact candidate distances internally for the
`k_frac` pass and then discards them when `want_dist=False`. The panel later
runs separate high- and low-D k=15 passes for density. Return/reuse the first
`k_density` radii from the shared pass where the accuracy contract permits it.

### Prepare for scale honestly

At 150M, `10,000 x k_frac(150,000)` neighbor-ID output is about 12 GB per space.
The current panel still allocates global anchor-by-k_frac arrays, and
`load_coords` reads full Parquet through Pandas. Do not claim 150M readiness.
Before 30M/150M, tile anchors through metric accumulation, stream coordinates,
and persist transforms without a second full in-memory copy, as already required
by the plan's P1 section.

## Verification performed in this review

No GPU work was launched by the reviewer; all tests used
`CUDA_VISIBLE_DEVICES=''` while the R1 ablation retained the GPU lease.

### Passing committed tests

```text
focused R0.1 tests: 46 passed, 1 CUDA-only skipped, 5 warnings
full repository:    89 passed, 1 CUDA-only skipped, 9 warnings
```

### New adversarial observations that need committed regressions

```text
default cosine horizon:
  planned=25, reported horizon=25, succeeded=25, positive-LR=1

controller stale output:
  pre-existing output + child `true` -> status=ok, done marker created,
  stale content unchanged

coordinate IDs:
  [10,11,12] subset IDs -> rejected because max >= len(coords)
  [0.2,1.2,2.2] IDs -> silently accepted as [0,1,2]

R1 graph preflight:
  200k fuzzy manifest -> absent
  2M fuzzy manifest   -> absent

held-out queries:
  200k: 19,925 unique of 20,000
  2M:   19,790 unique of 20,000

live A3 2x2:
  claimed on-dose=4.0, saved on-dose=1.0
```

## Recommended correction sequence

The implementing agent should work in this order:

1. **Immediately relabel the live ablation** and patch the factor-level/config
   assertions. Preserve completed off cells; schedule only corrected scale-4 on
   cells after the gate is reopened for GPU work.
2. **Repair schedule construction and add the adversarial accounting tests.**
   Give changed semantics a new schedule version.
3. **Make graph manifests mandatory and backfill/verify the exact 200k/2M fuzzy
   assets.** Decide whether existing R1 training is salvageable from that report.
4. **Unify panel projection, fix ID handling, unique held-out selection,
   exactness labeling, and provenance.** Extend the 2M golden.
5. **Harden the controller's completion/spec binding, static co-tenant policy,
   mandatory lease integration, and coordination updates.**
6. **Regenerate clean P0-F artifacts.** Run the full CPU suite and the isolated
   CUDA AMP regression under the controller.
7. **Rescore—not retrain—the existing kernel maps** on the fixed complete panel,
   all 200k seeds plus the 2M confirmation and cuML references. Add uncertainty
   and runtime/inference costs.
8. **Append log corrections and close R0.1 only from evidence.** Then make the
   R1 kernel decision, finish the corrected 2x2, and proceed to the remaining R1
   pilots. Keep the 8M bridge in front of any restored scale claim or Phase B.

## Definition of done for the next handoff

Do not mark R0.1 closed again until all of these are true:

- the new adversarial schedule, stale-output, ID, and manifest tests pass;
- every graph-backed R1 config resolves a content-bound matching manifest;
- every GPU R1 command, including complete scoring, emits controller/lease and
  completion evidence;
- one canonical panel implementation handles transductive and held-out paths;
- the expanded 2M golden passes and states exact/approximate scope honestly;
- the A3 and passport artifacts are generated from a clean pushed commit;
- the full suite plus isolated CUDA AMP regression pass;
- R1 rescoring records full provenance, unique queries, uncertainty,
  transductive reference, and runtime/inference cost;
- the logs say “provisional” until that table is complete and preserve the
  distinction between the historical attribution defect and today's empirical
  choice of legacy.

