# Basemap R0 implementation review and correction guide — 2026-07-14

## Status and decision

The correctness reset is the right research decision, but R0 should be
**reopened for a short R0.1 correction pass**. Do not start the R1 GPU
rebaseline yet.

The current implementation contains useful partial fixes, and the full
`latent-basemap` suite passes (`67 passed`). Adversarial checks nevertheless
found failures that the suite does not cover:

1. the corrected UMAP kernel produces NaN gradients at zero distance for the
   planned standard `b≈0.895` setting and can corrupt an entire model;
2. panel v2 has no projection metric, is not integrated into the runner, is
   not actually bounded-memory at 150M, and is not exact for high-dimensional
   near-duplicates;
3. the GPU controller can release its lease while its child remains alive and
   will continue a job chain after a failed predecessor;
4. graph manifests and endpoint-cosine validation exist only as unused
   helpers, so equal-length wrong graph/data pairings still pass;
5. stop-at-horizon accounting is incorrect, is not persisted, breaks the
   existing benchmark hook, and makes reported throughput misleading;
6. several research-log closure claims are stronger than their durable
   evidence.

Treat the current state as **R0 implementation tranche landed, exit gate not
passed**. Preserve the useful work, correct the issues below in priority order,
then change the status back to complete only after the explicit exit gate at
the end of this guide passes.

This guide follows the original review in
[basemap-research-review-2026-07-13.md](basemap-research-review-2026-07-13.md)
and audits the implementation recorded in
[2026-07-14_R0-correctness-freeze.md](../logs/process/2026-07-14_R0-correctness-freeze.md).

## What should remain unchanged

Do not discard the R0 work wholesale. These decisions are sound:

- Keep explicit `legacy_lp | umap` checkpoint semantics. Old checkpoints must
  continue to load as `legacy_lp`.
- Keep the corrected radial UMAP formula, after making its zero-distance
  backward pass safe.
- Keep the complete bypass of correlation loss when
  `correlation_weight == 0`.
- Keep early termination when no positive-learning-rate work remains.
- Keep the default rejection of a larger graph against a shorter data matrix;
  it prevents the known balanced-50M/150M corruption.
- Preserve the corrected A3 result. Its formula and stored numbers are
  internally consistent and `nomn` likely remains the legacy-kernel winner.
- Keep the amended research direction: aligned 30M next, int8 judged against
  original fp32 geometry, prompt-transfer pilot before production, and 150M
  described as a uniform-k15 scale proof.

## Priority map

| Priority | Work package | Blocks | Completion signal |
| --- | --- | --- | --- |
| P0-A | Kernel numerical safety | Every corrected-kernel R1 run | Standard `b≈0.895` survives exact-zero/self-edge training with finite gradients, parameters, and coordinates. |
| P0-B | Trainer schedule and accounting | Trustworthy R1 comparison and performance evidence | Update counters are exact, persisted, and drive stopping; benchmark and throughput tests pass. |
| P0-C | Canonical panel correctness and integration | Every R1 decision | Runner and CLI call the same complete evaluator; projection and ID alignment work; a durable golden artifact passes. |
| P0-D | GPU controller fail-closed behavior | Any unattended GPU run | Controller death cannot free the lease while its child runs; failed jobs stop the chain; all GPU entry points cooperate. |
| P0-E | Graph identity manifests | Any new graph-backed scale run | Graph build writes an expected node/data manifest and training compares it before loading edges. |
| P0-F | Durable artifacts and claims ledger | Reproducible R0 closure | A3/passport code and evidence are checked in; logs describe partial versus complete guarantees accurately. |
| P1 | 30M/150M memory and output streaming | Scale ladder after R1 | Scoring, transform, and coordinate persistence meet measured memory budgets at the prior rung. |

P0-A through P0-F are the R0.1 scope. P1 does not need to delay the 200k R1
experiments unless it is required by the canonical panel implementation, but
it must pass before the 30M rung.

## P0-A — make the corrected kernel safe at zero distance

### Observed failure

Current code in
`gsv:~/code/latent-basemap/basemap/pumap/parametric_umap/core.py::_low_dim_qs`
does the mathematically correct forward computation:

```python
r2 = delta.square().sum(dim=1)
radial = r2.pow(self.b)
```

For `b=0.895060879` and `r2=0`, autograd evaluates a singular derivative and
produces `0 * inf -> NaN`. The forward value remains `q=1`, so the existing
non-finite-loss guard does not notice. A training batch containing self-edges
made model parameters and transformed coordinates non-finite while
`nonfinite_skips` stayed zero.

The current zero-distance test uses only `b=1`, which has no singular
derivative and therefore does not cover the planned setting.

### Required implementation

Compute the low-dimensional kernel radial term in fp32 and avoid ever taking
`pow(b)` at an unclamped zero. One acceptable pattern is:

```python
delta32 = src.float() - dst.float()
r2 = delta32.square().sum(dim=1)
safe_r2 = r2.clamp_min(torch.finfo(r2.dtype).tiny)
radial_nonzero = safe_r2.pow(self.b)
radial = torch.where(r2 == 0, torch.zeros_like(radial_nonzero), radial_nonzero)
q = (1.0 + self.a * radial).reciprocal()
```

The exact implementation may differ, but it must satisfy all of these:

- `q(0) == 1` to numerical tolerance;
- the gradient with respect to both endpoints is finite and zero at exact
  equality for `b>0.5`;
- small nonzero distances retain the intended `r^(2b)` curve rather than being
  flattened by an unnecessarily large epsilon;
- autocast does not move the singular operation back to fp16;
- legacy-kernel behavior remains unchanged.

Also add a post-backward finite-gradient guard. The current code checks only
the scalar loss, which is insufficient when a finite forward pass has a
non-finite derivative. At minimum, abort rather than silently save a corrupted
model. Prefer recording a separate `nonfinite_gradient_skips` counter if the
policy is to skip a bounded number of batches.

### Required regression tests

Add tests for:

1. exact-zero value and gradient at `b=0.895060879`;
2. finite analytic/numerical gradients at several small nonzero radii;
3. exact self-edges in an end-to-end fit, asserting finite parameters and
   finite transformed coordinates;
4. duplicate feature rows connected by non-self edge IDs;
5. fp32 and CUDA autocast, when CUDA tests are available;
6. the existing `b=1`, large-distance, legacy-load, and checkpoint round-trip
   cases.

Do not accept a test that checks only a finite loss. Assert gradients, every
parameter tensor, and final coordinates.

### R1 configuration guard

No current experiment YAML explicitly contains `low_dim_kernel`. Copying an
old config therefore silently selects `legacy_lp`. Before R1:

- add `model.low_dim_kernel` explicitly to every R1 YAML;
- have the R1 launcher print and assert the selected kernel before acquiring
  the GPU lease;
- stamp kernel, `a`, `b`, spread/min-dist convention, and formula version into
  results and checkpoints;
- retain `legacy_lp` fallback only for old config/checkpoint compatibility.

Pre-register two distinct comparisons instead of conflating them:

1. **formula isolation:** legacy versus corrected with identical `a=b=1`;
2. **standard UMAP curve:** corrected kernel with the fitted standard
   `a≈1.57694346`, `b≈0.895060879` values for the chosen spread/min-dist.

The first identifies the effect of the formula. The second supports comparison
to standard UMAP references.

## P0-B — repair schedule semantics, accounting, and performance telemetry

### Observed failures

The early-stop direction is correct, but the current counters do not describe
what happened:

- `total_steps_estimate=0` with a cosine schedule becomes a one-iteration run;
- the LR is read after `scheduler.step()`, so an update performed with positive
  LR can be recorded as zero-LR;
- AMP overflow can skip `optimizer.step()` while `global_step` still advances
  toward the horizon;
- `_train_stats` is not included in `results.json` or `manifest.json`;
- reaching the generic horizon branch bypasses benchmark finalization, leaving
  `_bench_seconds=None`;
- rate logging and ETA use the full epoch plan rather than the actual stop
  budget;
- the runner reports `n_train * n_epochs / train_time`, even when only a small
  fraction of those epochs execute.

The current loose test (`optimizer_steps <= 105`) cannot distinguish correct
accounting from the observed off-by-one behavior.

### Required counter model

Use separate counters with explicit meanings:

- `attempted_batches` — finite and non-finite batch attempts;
- `finite_loss_batches`;
- `optimizer_steps_attempted`;
- `optimizer_steps_succeeded` — excludes AMP overflow;
- `positive_lr_optimizer_steps` — uses the LR that was applied to the update,
  captured before `optimizer.step()`;
- `scheduler_steps`;
- `nonfinite_loss_skips`;
- `nonfinite_gradient_skips`;
- `amp_overflow_skips`.

The schedule/horizon must advance only on the event its definition claims to
measure. If the horizon is an optimizer-update budget, AMP-skipped updates must
not consume it. Capture `lr_used` before stepping the optimizer and scheduler.

For cosine schedules, either:

- derive the horizon from the planned loop when `total_steps_estimate <= 0`, or
- reject the config with a clear error.

Do not silently turn it into one step. Also reject or explicitly define
`warmup_steps >= horizon`.

Preserve the historical active-update sequence where compatibility matters:
the early-stop test should compare final model tensors against a reference
loop that continues through the zero-LR tail. If schedule semantics are
intentionally changed, record that as a new schedule version and use it for
both arms of R1.

### Persistence and reporting

Persist the complete accounting block in both `results.json` and the run
manifest. Record:

- planned iterations and executed iterations;
- LR horizon and schedule version;
- all counters above;
- first, peak, and final LR;
- effective edge pairs, positive pairs, negative pairs, and feature endpoint
  forwards;
- updates/s, edge-pairs/s, and feature-rows/s;
- stop reason.

Replace `n_train * n_epochs / train_time` as the headline throughput. It is not
a meaningful unit for edge SGD and becomes grossly inflated after early stop.

Make benchmark timing finalize on every exit path, ideally via one shared
finalization block or `try/finally`. ETA should use remaining effective updates
to the actual stop target.

### Required regression tests

1. A horizon of 100 produces the exact pre-registered number of successful
   positive-LR updates, not merely `<=105`.
2. Default/zero horizon either derives the planned loop or raises before
   training.
3. A mocked AMP overflow does not advance the successful-update horizon or
   scheduler.
4. Final weights match a reference implementation at the zero-LR boundary.
5. `_max_train_steps` populates `_bench_seconds` and stops at the requested
   measured-step count.
6. Runner output contains the persisted accounting and uses it for throughput.
7. A partial final epoch still emits aggregate metrics and an explicit stop
   reason.

## P0-C — replace panel v2 with one complete, integrated evaluator

### Current status

`gsv:~/code/latent-basemap/basemap/panel_v2.py` is a useful prototype, not yet
the canonical decision panel described by the logs.

Current gaps:

- no projection-fidelity implementation;
- no runner or CLI integration;
- no persisted 200k equality result or 2M golden artifact;
- ID handling checks monotonicity rather than alignment;
- the same `restrict` argument is incorrectly shared by FFR and purity;
- no finite/norm/collapse/radius-order guards;
- no multi-shard raw embedding loader for the actual 150M corpus;
- `k_clust` is unused and centroid provenance is absent;
- metric functions recompute high- and low-dimensional neighbours repeatedly;
- output provenance depends on caller-supplied extras rather than mandatory
  hashes.

### Correct the false FFR guard

The existing test uses `N=3000`. Because
`k_frac=max(10, ceil(0.001*N))=10`, FFR and recall@10 are identical by
construction. The observed values are both `0.0294`; the test's `ffr >= r10`
assertion is tautological.

Move the formula to a small pure function that scores explicit neighbor-ID
matrices. Construct a deterministic test where:

- the true high-dimensional top 10 are absent from low-dimensional top 10;
- those same IDs occur in positions 11 through 20 of the low-dimensional
  `k_frac` set;
- recall@10 is exactly 0;
- FFR is exactly 1.

This test should not need a large corpus or GPU.

### Define one canonical API

The runner and standalone CLI must call the same core function. A suggested
shape is:

```python
score_panel(
    X,
    Z,
    *,
    config,
    x_ids=None,
    z_ids=None,
    centroids_by_k=None,
    anchor_masks=None,
    projection=None,
    provenance,
)
```

Requirements:

- `x_ids` and `z_ids` are compared exactly when both are supplied;
- if `Z` references rows of a full `X`, gather `X[z_ids]` explicitly;
- if `X` is already aligned, require its row IDs and compare them to `z_ids`;
- reject duplicate, non-integral, negative, and out-of-range IDs;
- if both `ls_index` and `row_id` exist, require them to agree or require the
  caller to choose one explicitly;
- never infer alignment from sorting alone;
- use separate masks or index sets for FFR, purity, density, and any
  per-corpus/per-language panels.

For the historical mixed-corpus protocol, FFR uses all sampled anchors while
purity may use only FineWeb anchors. The API must express that directly.

### Implement projection fidelity

Projection scoring is mandatory before panel v2 can be called complete.
Record and validate:

- frozen query-array path and hash;
- proof that query IDs are outside the training rows;
- model/checkpoint hash and embedding convention;
- projected coordinate dimensions;
- high-dimensional query-to-corpus top 10;
- low-dimensional projected-query-to-map top `k_frac`;
- the same fixed-fraction intersection formula used by transductive FFR;
- random/untrained floor when required by the gate.

Never place transductive and held-out projection scores in the same unlabeled
table column.

### Make the large scorer genuinely bounded

At 150M, `k_frac=150,000`. The current global output array for one neighbor
space is `10,000 × 150,000 × 8B = 12 GB`; purity holds high and low arrays at
once, approximately 24 GB. The `corpus_chunk` option is unused, and GPU top-k
merge temporaries can consume most of a 32 GB card.

Required architecture:

1. Process a bounded anchor tile.
2. Stream explicit corpus chunks controlled by the config.
3. Maintain only that tile's running candidates.
4. Derive FFR, recall@10, purity counts, and density radii immediately.
5. Discard tile neighbors before processing the next anchors.
6. Reuse one high-dimensional and one low-dimensional pass for every metric
   that shares the same anchor set.
7. Cache map-independent high-dimensional neighbors and centroid labels under
   content-addressed keys for multi-seed/map comparisons.
8. Keep the full 2D/3D map resident once when it fits, instead of copying it
   from host for every small anchor tile.

For the 150M raw substrate, support an ordered list/directory of shards through
the existing lazy concatenation abstraction. Validate that every raw file size
is divisible by `dim * dtype.itemsize`; never silently ignore trailing bytes.

Use streaming PyArrow row groups or a memory-mapped coordinate format instead
of reading a 150M-row Parquet file into Pandas.

### Correct high-dimensional exactness

The current norm-expansion ranking can tie or misrank near-duplicate
high-dimensional rows. Exact-gathering distances after top-k does not repair a
neighbor that was never selected, and the gathered candidates are not reranked
after recomputation.

Choose one of these honest contracts:

- implement a candidate-overselect plus exact-rerank scheme with a tested
  boundary-safety rule for near ties; or
- call the result approximate, quantify its error against a direct fp64
  reference, and set an acceptance tolerance.

Do not label the current path exact. Add adversarial tests with more than `k`
near-duplicate candidates and compare both neighbor IDs and radii, not only the
final density correlation.

For unit-normalized spaces, dot-product ranking is mathematically equivalent to
L2 and avoids one cancellation-prone subtraction, but float32 near ties still
require exact reranking or an explicit approximation contract.

### Mandatory output provenance

Every panel JSON should include:

- formula and panel schema version;
- code commit and dirty status;
- `N`, dimensions, dtype, metric convention, `k_hit`, `k_frac`, density `k`;
- anchor IDs and hash, not just positions;
- data, coordinate, centroid, query, and checkpoint fingerprints;
- coordinate ID column and alignment result;
- per-metric anchor counts/restrictions;
- exact versus approximate algorithm declaration;
- peak host RAM, peak GPU memory, wall time, and device;
- all guard outcomes.

### Golden validation gate

Persist a checked-in configuration plus result manifest for a 2M validation:

- compare the new streamed panel to a direct/brute or previously validated
  exact implementation;
- use pre-registered tolerances for FFR, recall@10, purity, density, and
  projection;
- cover near-duplicates, 3D coordinates, shuffled IDs, mixed-corpus masks,
  and raw multi-shard input;
- record peak memory so “bounded” is an observed property, not a code comment;
- prove the runner and CLI produce byte-equivalent metric payloads after
  removing timestamps/runtime telemetry.

## P0-D — make the GPU controller fail closed

### Observed failures

`gsv:~/code/latent-basemap/basemap/run_controller.py` protects only processes
that voluntarily use the same `flock` path. It currently does not guarantee
one GPU job:

- direct experiment and scoring commands bypass it;
- pre-existing GPU processes are recorded but do not block launch;
- killing the controller leaves the child alive while releasing the lease;
- a new controller can then acquire the lease and overlap the orphan;
- a failed job does not stop later jobs;
- arbitrary marker existence is treated as successful completion;
- the pre-launch manifest is never finalized with exit status.

During this review, `nvidia-smi` showed a live Latent Scope process using
738 MiB while `coordination/gpu-basemap.json` reported no current job. The
controller would have recorded it and launched anyway.

### Required process/lease behavior

The lease must remain held for the lifetime of the GPU child even if the
controller is killed. A robust design is:

- pass an inheritable lease FD into the child so the OS lock remains held until
  the child exits; and
- start the child in its own process group/session so graceful controller
  signals can be forwarded to the complete tree.

Record controller PID, child PID, process-group ID, lease identity, and command
in a durable running manifest. On graceful shutdown, forward the signal, wait
for a bounded period, escalate if necessary, and only then finish the record.
The inherited lease is the protection for uncatchable controller death.

### Required job-chain behavior

- Stop the chain on nonzero exit, missing outputs, or invalid completion
  manifest unless a job explicitly declares `continue_on_failure`.
- Make dependencies explicit; do not rely on prose saying predecessor markers
  will appear.
- Let the controller create an atomic completion record only after exit zero
  and declared output validation. Do not use a model/coords file itself as the
  success marker.
- Write manifests atomically and finalize them with status, exit code, elapsed
  time, output hashes, post-run GPU snapshot, and stop reason.
- Persist the controller summary rather than only printing it to stdout.

### Co-tenant policy and integration

Define allowed background GPU services and their resource budget. Before a
large job, fail or wait if an unknown compute PID is present or free VRAM is
below the job requirement. Merely recording co-tenancy is not isolation.

Route these through the controller/lease:

- `experiments.run_experiment` GPU launches;
- panel scoring;
- graph/index validation that chooses CUDA;
- benchmark scripts;
- orchestration job chains.

Retire the shell watchers only after the replacement job specs are checked in
and active entry points refuse unsafe direct launches, or require an explicit
diagnostic override.

### Required regression tests

1. Cross-process lease exclusion, not only two objects in one process.
2. Kill the controller and verify the child remains protected by the lease.
3. Kill the child and verify the lease eventually releases.
4. Nonzero job 1 prevents dependent job 2.
5. Exit zero without declared outputs is failure.
6. A stale/partial marker does not skip work.
7. Unknown pre-existing GPU PID triggers the configured policy.
8. Final manifest contains success/failure and post-run telemetry.

Use CPU sleep/touch subprocesses for lifecycle tests; they do not need a GPU.

## P0-E — enforce graph identity rather than only counts and bounds

### What the current fix successfully prevents

The training path now rejects `n_nodes > n_train` unless prefix filtering is
explicitly enabled. This blocks the known attempt to apply the 150M blocked
graph to the differently ordered balanced 50M matrix. Keep this default.

### Remaining gap

The new `graph_manifest`, `write_manifest`, and endpoint-cosine functions are
not called by graph construction or training. Equal-length data with a wrong
row order still passes because training checks only node count and endpoint
bounds.

The current manifest computes a sample fingerprint but has no expected value
to compare against. It therefore records an observation rather than validating
identity.

### Required manifest contract

Create the node manifest when the graph is built. It should contain:

- graph schema/version and builder commit;
- graph path, size, content hash, edge count, endpoint min/max, `k`, metric,
  directed/symmetrized status, and weight semantics;
- exact `n_nodes` and node-ID namespace;
- ordered corpus/shard list with row ranges, sizes, hashes or stable artifact
  IDs, dtype, dimensions, and loader convention;
- node-order construction rule and any compaction/remap hash;
- a deterministic data fingerprint sampled by stored row IDs;
- endpoint-cosine probe IDs, edge/random cosine, threshold, and result;
- whether a prefix relationship is allowed and the exact parent/prefix
  manifest hashes.

At training time, build the data-side identity from the actual loaded matrix
and compare it to the graph's expected manifest before constructing samplers.
Length equality is necessary but not sufficient.

Always validate all original endpoints against `[0, n_nodes)` before optional
filtering. Negative sentinels and IDs beyond the declared graph must raise;
they must not disappear into a prefix mask. Prefix filtering should require a
verified parent/prefix manifest relationship rather than a mutable model
attribute.

The endpoint-cosine check should accept an explicit device and run under the
GPU lease when CUDA is selected.

### Required regression tests

- same length plus shuffled data fails manifest comparison;
- same length plus one changed shard fails;
- matching manifest passes;
- negative and out-of-graph IDs raise in both aligned and prefix modes;
- a verified literal prefix passes and a balanced subset of the same length
  fails;
- endpoint-cosine results and manifest are produced by the real graph-build
  and training entry points, not only unit helpers.

## P0-F — make R0 evidence durable and correct the record

### A3 rescore

The stored A3 formula is correct, and the `nomn` result is likely valid legacy
evidence. Its implementation is currently machine-local at
`gsv:/data/latent-basemap/track1/score_a3_rescore.py`.

Move the scorer into `latent-basemap` and replace “latest glob” run selection
with an explicit config that pins all six run directories. Record:

- scorer/script hash and repository commit/dirty status;
- run directory and coordinate hash per seed;
- data, labels, centroid, and anchor hashes;
- exact metric formula/version and restrictions;
- output path and generation command.

Add the deterministic pure-neighbor FFR guard described above. The current
random geometric test does not implement the claimed guard.

### MiniLM passport

The corrected `top2_pc_var≈0.0453` interpretation is mathematically plausible,
but only the edited JSON is durable. The generator and exact 201k sample
provenance are absent.

Check in a deterministic passport generator that records sample row IDs,
ordered shards, total-variance formula, PCA/SVD method, seed, and code/data
hashes. Add a synthetic covariance test that fails if the denominator is only
the leading ten singular values.

### Repository durability

At review time:

- `latent-basemap` R0 commits existed only on the local branch, six commits
  ahead of `origin/main`;
- the original review guide was untracked in `latent-labs` even though the plan
  cites it;
- historical and active experiment YAMLs were untracked;
- the A3 scorer and passport correction lived under `/data`.

Do not begin an unattended R1 chain until the implementation, exact configs,
and evidence needed to reproduce its decision are committed and pushed.
Preserve unrelated worktree and coordination changes.

### Correct the logs without rewriting history

Add a new dated correction/status entry and amend the active R0 process log to
say R0 was reopened after implementation review. Correct these claims:

- “R0 complete / 9 of 9 Phase-0 items” -> implementation tranche complete,
  exit gate pending;
- “all runs shared the 500k horizon” -> false;
- “accounting persists” -> pending runner integration;
- “controller replaces watchers and guarantees isolation” -> pending
  fail-closed integration;
- “graph manifest and endpoint cosine are wired” -> only bounds/count guard is
  wired;
- “panel includes projection and scales to 150M” -> pending;
- “synthetic recall@10=0, FFR=1 guard passes” -> pending real guard.

The actual legacy scale-ladder horizons were:

| Rung | LR horizon |
| --- | ---: |
| 200k | 500,000 |
| 500k | 916,000 |
| 2M | 366,000 |
| 4M | 500,000 |
| 8M | 500,000 |

Therefore the legacy seed-42 FFR ladder remains useful observational evidence,
but it was not matched in active updates. Update the claims ledger accordingly.

Also resolve these active-plan contradictions:

- the standing-facts table still presents legacy capacity/3D/scale results as
  frozen decisions despite the R1 rebaseline;
- the old Gate A text still says panel v2 is frozen;
- the Phase D prompt section says prompt choice does not change the science,
  while the claims ledger correctly calls transfer untested;
- the topic log's R0 progress paragraph still says panel and graph work remain
  even though a later entry calls R0 complete.

## P1 — performance and memory work required before 30M/150M

These items need not expand the 200k R1 correction, but they are binding before
the next scale rung.

### Stream transformation output

`ParametricUMAP.transform()` retains every output chunk and then concatenates a
second full array. At scale, write directly into a preallocated `.npy` memmap
or Parquet/Arrow row groups. Do the same for coordinate persistence; avoid a
full Pandas DataFrame and a redundant identity int64 ID column when positional
identity is manifest-verified.

### Reuse evaluation work

- Compute/cached high-dimensional neighbors once per data/anchor fingerprint.
- Fuse FFR, recall, purity, and density derivations from shared neighbor passes.
- Cache centroid labels per data/centroid fingerprint rather than assigning
  every row for every map.
- Separate correctness-validation mode from scale mode, but give both explicit
  accuracy contracts.

### Measure the real pipeline

Record isolated:

- updates/s and edge-pairs/s;
- sampler, gather/H2D, forward, loss, backward, transform, and scoring time;
- GPU utilization, power, VRAM, host RSS, page faults, and I/O rate;
- co-running PIDs and controller/lease identity.

Do not compare old `n_train*n_epochs/train_time` values to the corrected
throughput units.

### Validate memory at the prior rung

Before 30M scoring, run the complete panel at 2M and 15M/30M with peak host/GPU
telemetry. Before 150M, demonstrate that:

- the scorer never allocates global `anchors × k_frac` matrices;
- raw shards remain lazy;
- coordinates are streamed;
- transform and persistence do not duplicate full arrays;
- the uniform graph path does not construct an unnecessary float64 weighted
  CDF;
- the controller observes an isolated resource envelope.

## R1 scientific plan after R0.1 passes

The slim R1 direction remains good, with two amendments.

### 1. Restore matched active-update evidence

The earlier claim that the scale ladder accidentally shared 500k active
updates is false. Use one explicit update budget and schedule version for the
corrected-kernel scale comparison.

Recommended minimum:

1. 200k legacy versus corrected, three seeds, identical artifacts and
   accounting;
2. corrected standard-curve setting at 200k, three seeds;
3. one 2M confirmation using the same decision panel and declared active
   budget;
4. one matched-budget 8M bridge before reinstating the “FFR flat with scale”
   headline.

The 8M bridge is more valuable than carrying an uncontrolled scale claim into
30M. Early stopping makes it much cheaper than the historical loop.

### 2. Use the complete decision panel

R1 decisions require, at minimum:

- transductive FFR and separately labeled recall@10;
- purity at both frozen centroid granularities, with explicit anchor scope;
- density with its exact/approximate contract;
- held-out projection fidelity and floor;
- finite/norm/collapse guards;
- three-seed uncertainty for the method/recipe decision;
- runtime and inference-cost comparison;
- kNN-regressor OOS baseline and transductive cuML/umap-learn reference.

Deferring NUMAP is an acceptable owner scope decision for the first triage, but
do not claim broad method superiority without a neural/OOS comparator if the
corrected model and kNN-regressor are close or the result is ambiguous.

Continue with the planned 2x2 mid-near × weighted-sampling ablation, prompt
pilot, and sparse-anchor self-growth pilot only after the shared evaluator and
accounting are in place.

## R0.1 exit gate

R0.1 is complete only when all of the following are true:

### Code and tests

- [ ] Standard `b≈0.895` zero-distance/self-edge training has finite gradients,
      parameters, and coordinates.
- [ ] Successful positive-LR optimizer updates are counted exactly and drive
      the horizon; AMP overflow behavior is tested.
- [ ] Zero/default horizon behavior is explicit and safe.
- [ ] Benchmark timing, ETA, partial-epoch finalization, and throughput tests
      pass.
- [ ] The real FFR-vs-recall guard produces exactly `1` versus `0` from
      deterministic neighbor matrices.
- [ ] Panel projection, ID alignment, per-metric restrictions, multi-shard raw
      loading, and near-duplicate neighbor tests pass.
- [ ] Controller crash, cross-process exclusion, failed-dependency, stale
      marker, and co-tenant policy tests pass.
- [ ] Equal-length wrong graph/data ordering fails by manifest.
- [ ] The full repository suite passes.

### Integration and durable evidence

- [ ] Runner and standalone CLI call the same panel code and match on a toy
      graph.
- [ ] A durable 2M panel golden artifact passes declared metric tolerances and
      records peak memory.
- [ ] Trainer accounting is present in `results.json` and the run manifest.
- [ ] Every graph-backed config used by R1 resolves to a matching graph/data
      manifest before GPU launch.
- [ ] Every GPU command in the R1 job spec runs under the fail-closed lease.
- [ ] A3 rescore and MiniLM passport generators/configs/results are checked in
      with hashes.
- [ ] R1 configs explicitly stamp kernel, `a`, `b`, schedule version, update
      budget, data/graph artifacts, and panel config.
- [ ] Local R0 commits and the review/evidence documents are pushed.

### Research record

- [ ] The R0 process log says the implementation was reviewed and reopened,
      then records the eventual R0.1 closure evidence.
- [ ] The topic claims ledger retracts the “all runs shared 500k” statement and
      labels the old scale ladder as unmatched-update legacy evidence.
- [ ] Panel/controller/manifest claims describe verified integrations, not
      helper modules.
- [ ] The next status unambiguously says whether R1 may start.

Until this checklist passes, the correct operational status is:

> **Program remains paused. R0 implementation exists but its exit gate is not
> yet satisfied; do not launch R1 or resume Phases B/C/D.**

## Verification evidence from this review

Existing tests:

```text
24 focused R0 pytest tests passed
67 full latent-basemap pytest tests passed, 4 warnings
```

Adversarial checks that must become regressions:

```text
standard UMAP b=0.895, zero distance:
  q = 1.0
  gradient = [nan, nan]

self-edge end-to-end corrected-kernel fit:
  finite_parameters = false
  finite_coords = false
  nonfinite_skips = 0

panel FFR guard as currently written:
  k_frac = 10
  ffr = 0.0294
  recall@10 = 0.0294

controller killed while child sleeps:
  child_alive_after_controller_kill = true
  lease_reacquired = true

failed controller job followed by second job:
  first = exit_1
  second = ok

cosine schedule with total_steps_estimate=0:
  planned_loop_iters = 640
  stop_step = 1
  reported optimizer_steps = 0

benchmark hook with a three-step cap:
  training stopped at step 3
  _bench_seconds = None

raw embedding file with one trailing byte:
  accepted rather than rejected

ascending offset coordinate IDs:
  accepted without proving alignment to X
```

Passing the existing suite is necessary, but none of these failures should be
considered closed until the corresponding adversarial check is a committed
automated regression test.
