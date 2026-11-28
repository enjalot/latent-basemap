# Basemap R0.1 closure and performance review — 2026-07-15

**Review window:** the work after
`guides/basemap-r0.1-r1-overnight-review-2026-07-14.md`, through
`latent-basemap` commit `b67f575` and `latent-labs` commit `eec9d21`; the saved
R1/overnight artifacts and logs on GSV; and the current CPU test suite.

**Purpose:** a corrective handoff for the agent implementing R0.1/R1. This is a
review document, not a rewrite of the historical research record.

## Decision

Do **not** accept the current “R0.1 CLOSED” entry as written. R0.1 is close, and
much of the overnight work is good, but it needs one narrow correction tranche
before closure can be reinstated.

The most important finding is not an inherent 8M sampler bottleneck:

> The overnight 8M jobs requested weighted sampling but actually fell through
> to the legacy, lazy-memmap sampler. That sampler still ignores
> `weighted_edge_sampling`, so both alleged weighted bridge maps were trained
> with **uniform edge sampling**. The same fallback explains the 39 updates/s.

The saved log says this before the first optimizer update:

```text
02:56:39 Edge-list mode: legacy sampler path
          (auto: too large (need ~21.97 GB > avail ~2.24 GB))
02:56:39 Edge-list mode: lazy per-batch feature indexing (memmap-safe).
03:01:15 update 10000/500000 | 36 upd/s | ETA 3.7h
```

This invalidates closure item 4 as a **weighted, matched-recipe** 8M bridge and
also invalidates the log's diagnosis that the GPU-resident weighted CDF sampler
was slow. The run never used that sampler.

There is a second blocker in the scoring fix. Commit `dfb1056` avoids the 8M OOM
by disabling exact reranking whenever `want_dist=False`, including the high-D
neighbor IDs used for FFR. The test cited as validating the change still calls
`want_dist=True` and therefore tests the old reranked path. On the test's own
near-duplicate construction, the production ID path measures only **0.9639 mean
top-15 recall, 0.80 minimum**, versus 1.0 for the reranked path; top-10 sets
differ in 6 of 24 rows. The statement that top-10 set metrics are immune to
reordering is false at the top-10 boundary.

No 8M extension, 30M rung, capacity run, or 3D run should start until the
weighted-path and scorer corrections below pass. Preserve the two completed
maps as useful **uniform-edge fallback diagnostics**; do not delete them and do
not present them as the weighted bridge.

## Closure status, item by item

| registered item | reviewed status | disposition |
| --- | --- | --- |
| 1. Corrected 2×2, 3 seeds | **Pass** | The true `mn_weight_scale=4` cells, v3 budget, complete panel, and three-seed effects are real. Retain the maps and conclusion. Report density uncertainty, not only its mean. |
| 2. A3 8M canonical regeneration | **Pass for panel v2.1** | Six pinned maps were scored from clean commit `b92c4a0` under controller `ctl-15f075b4`; `nomn` wins FFR and purity. Once panel v2.2 lands, rescore rather than retrain so all scale evidence shares one formula. |
| 3a. kNN-regressor index/query cost | **Partial** | The measured query rates are useful (35.3k q/s at 200k, 4.2k q/s at 2M), but only query search was timed. No durable checked-in payload records build/add time, index/RSS/VRAM, or end-to-end coordinate regression. |
| 3b. Real-2M golden extended to purity/projection | **Not a golden pass** | `golden_2m_extended.json` contains scores only. It has no independent reference, deltas, tolerances, `passed`, peak memory, formula/code provenance, or generator record. The overnight function failed before returning; the tiny JSON was assembled afterward. |
| 4. Matched-budget weighted 8M bridge | **Fail** | Both runs selected `EdgeListBalancedIterator`, which samples uniformly. Their later 2k-anchor scores also use the newly unvalidated ID path. Retrain after fail-closed sampler selection; do not merely rescore these maps. |

Cross-cutting R0.1 contracts also remain incomplete:

- `require_active_lease()` accepts a process whenever **any** process holds the
  lock, not only when this process inherited/owns the lease FD. A direct process
  can therefore enter while a controller job owns the lease.
- Controller completion digests bind argv/cwd/output names, but not config
  contents, scorer code, input artifacts, or the git commit. The same argv would
  currently skip A3 regeneration after a scorer change.
- `graph_manifest.v2` records full graph and shard hashes, but the training gate
  only checks a 2,048-row data fingerprint. It never compares the current graph
  file to `graph_sha` or the current shards to `data_shard_sha`.
- The overnight driver held the lease directly, swallowed phase failures, and
  continued. It did not produce controller job/done manifests for the bridge or
  its rescoring.

These are future-safety defects. They do not erase the clean A3 or corrected
2×2 evidence, but they must be fixed before another unattended chain.

## What is solid and should be retained

### Schedule v3 and accounting

The v3 schedule behaved correctly in the 12 corrected ablation runs and the two
bridge attempts: exactly 500,000 successful positive-LR updates, update 0 at a
positive LR, separate AMP/model-gradient counts, and fail-closed budget status.
The current CPU suite passes **109 tests with 1 CUDA-only skip**. Do not disturb
this implementation while changing the input path.

### Corrected 2×2 result

The three-seed paired effects are much more informative than the mean-only log:

| effect | FFR mean±sd | purity-1024 mean±sd | projection mean±sd | density mean±sd |
| --- | ---: | ---: | ---: | ---: |
| weighted − uniform | +0.0677±0.0021 | −0.0665±0.0053 | +0.0067±0.0008 | +0.0188±0.0365 |
| mid-near×4 − off | −0.0083±0.0026 | −0.0111±0.0007 | −0.0081±0.0022 | +0.0293±0.0349 |

Thus:

- rejecting mid-near is well supported on FFR, purity, and projection;
- its apparent density benefit is noisy across seeds and should not be quoted
  as a stable `+0.029` without the sd/range;
- weighting has a robust FFR/projection gain and a robust purity-ratio decrease;
  the already-registered R2 numerator analysis is still needed before deciding
  whether the ratio decrease is a semantic loss or reduced over-separation.

### R1 kernel evidence

The 200k/2M kernel maps and clean rescoring remain useful. Their actual training
logs show device-resident or weighted hybrid samplers, not the silent uniform
fallback seen at 8M. The appropriate conclusion remains:

> `legacy_lp` is the provisional kernel under the registered priority; it is a
> custom graph-layout objective, not standard parametric UMAP. The 8M result does
> not yet restore the matched-recipe scale claim.

Do not retrain the 200k/2M kernel panel because of this review. Fix and rerun only
the bridge, then do the R2 purity-numerator write-up.

## Performance incident: what actually happened

The two performance problems were predictable path/allocation problems, not one
mysterious scale effect.

### Training causal chain

1. `phase_golden_2m_extended()` ran a large panel in the same Python process,
   then failed on the `np.arange(len, np.int64)` typo. PyTorch's allocator kept
   the panel's cached VRAM.
2. `_build_8m_cfg()` inherited `gpu_resident_data:auto` and a **16 GB** resident
   budget from `jina_en_8m_nested.yaml`. A fully resident weighted 8M path needs
   about **21.97 decimal GB** before model/activation headroom:

   ```text
   X fp16                 8,000,000 × 768 × 2 B = 12.288 GB
   src+dst int32        605,184,300 × 8 B       =  4.841 GB
   weighted CDF fp64    605,184,300 × 8 B       =  4.841 GB
                                                   ---------
                                                    21.970 GB
   ```

3. With only 2.24 GB admitted as available, X alone could not enter the hybrid
   path either, so the runner selected legacy/lazy input.
4. `core.py:362-369` constructs `EdgeListBalancedIterator` without a weighted
   argument. Its `__iter__` uniformly permutes all edges. The declared recipe
   silently changed.
5. The first 10k-step rate window reported 36 updates/s after about 4.5 minutes,
   but it was informational only. The job ran all 500k updates, then the next
   seed repeated the same fallback.

The comparison is stark:

| execution | actual path | positive sampling | updates/s |
| --- | --- | --- | ---: |
| current R1 200k/2M | resident or hybrid | weighted | 282–298 |
| historical 8M A3 | forced resident | weighted | about 270 (2.95M updates / 10,943 s) |
| overnight bridge | legacy lazy memmap | **uniform despite config** | 38.8–39.5 |

So the observed regression is roughly **6.8× versus historical resident 8M**
and **7.1–7.7× versus current R1 ≤2M**, not an intrinsic 5× weighted-CDF scale
penalty. At the historical resident rate, 500k updates are about 31 minutes of
pure training, rather than 3.5 hours.

Do not optimize alias sampling first. Restore and measure the intended path
first; the resident weighted implementation has already demonstrated adequate
8M throughput. Alias/hierarchical sampling is a later option if a phase-resolved
profile shows CDF search is the next bottleneck.

### Scoring causal chain

The driver scored every bridge map twice:

- `cfg.eval.metrics = ["panel_v2"]` made `run_single_experiment()` run the
  built-in 10k-anchor panel. It succeeded in about **2,106 s/map**, at roughly
  17.3 GiB peak GPU allocation.
- `phase_8m_program()` then called `score_panel()` again with 2k anchors and a
  smaller 500k corpus chunk.

The second configuration deterministically requested the allocation that OOM'd:

```text
anchor chunk = block_elems / corpus_chunk = 500,000,000 / 500,000 = 1,000
candidates   = k_frac + overselect + self = 8,000 + 8 + 1 = 8,009
rerank gather = 1,000 × 8,009 × 768 × 4 B
              = 24.60 GB = 22.91 GiB
```

Reducing total anchors from 10k to 2k did not reduce that per-tile allocation:
the anchor tile remained 1,000. A shape-only preflight could have rejected it
without loading a coordinate or touching the GPU.

Commit `dfb1056` made the duplicate rescore fast by skipping the rerank, but it
changed FFR's high-D top-10 IDs. Its justification—“near-duplicate reordering
cannot change a top-10 set-intersection”—confuses reordering inside a set with
membership changes at the top-10 boundary.

## Yes, these regressions should be caught much sooner

There were five available interception points. Today's work should make each
one executable rather than advisory.

1. **Semantic path admission, before training:** a weighted request may select
   only a sampler proven to implement weighted sampling. Any uniform fallback
   must raise before model initialization.
2. **Expected-path admission, before training:** scale configs should declare
   `required_input_pipeline: device | hybrid | any`. The 8M bridge should require
   `device` for its first rerun; a fallback is an error, not a warning.
3. **Short real-data canary:** warm up, measure roughly 1,000 steps, and enforce
   a hardware/config-keyed rate floor before committing to 500k. A conservative
   8M h1024 floor of 200 updates/s would have stopped this job in under a minute.
4. **Allocation/work estimator, before scoring:** compute peak bytes and work by
   stage from `(N, D, anchors, k_frac, corpus_chunk, block_elems)`. Refuse a
   stage above its memory cap and print the term that dominates.
5. **Fail-fast job DAG:** a failed golden phase or failed score should block
   dependent work. Independent exploratory jobs may opt into
   `continue_on_failure`; correctness-gate jobs must not.

The existing 10k-step logging was useful, but a human/agent had to notice and
kill the job. Performance gates need the same fail-closed treatment as update
budgets and graph identity.

## Correct implementation

### 1. Make sampler semantics and path selection explicit

Add a structured input-pipeline decision, not just `_fast_device_path: bool`:

```text
pipeline: device | hybrid | legacy
sampler_class: DeviceEdgeSampler | HostStreamEdgeSampler | EdgeListBalancedIterator
positive_sampling: weighted_with_replacement | uniform_with_replacement | uniform_epoch
x_residency: device_fp16 | host_memmap
estimated_resident_bytes / admitted_bytes / free_bytes
```

Persist it in `train_accounting`, `results.json`, and the run manifest before
the first update.

For correctness, choose one of these implementations now:

- preferred short fix: if `weighted_edge_sampling=True` and path selection
  reaches `EdgeListBalancedIterator`, raise a clear error before training;
- acceptable larger fix: implement and distribution-test weighted sampling in
  that iterator, while retaining the explicit semantic stamp.

Never silently downgrade. Also add `required_input_pipeline` to experiment
config. For the repaired 8M bridge, run from a fresh process with `auto` and a
large enough budget (historical evidence says about 30 GB) and require the
device path. Avoid blind `force=True`: admission should still account for the
model, activation, service, and safety headroom.

### 2. Isolate GPU phases by process

Use the controller as a DAG of subprocess jobs:

```text
8M canary -> seed-42 train -> seed-43 train -> shared reference cache -> score both
```

Training jobs should save model/coords and exit. Scoring should happen only in a
fresh process after training memory is released. Do not run a built-in panel and
then call the same panel again. `gc.collect()` plus
`torch.cuda.empty_cache()` is useful defensive cleanup, but process exit is the
reliable allocator boundary.

### 3. Repair panel correctness without restoring the 24 GB gather

Bump the formula/version when semantics change; do not overwrite panel v2.1
evidence in place.

Recommended design:

1. Produce the high-D `k_hit` truth through a dedicated small-candidate,
   exact-reranked pass. FFR and recall use this result. Do not obtain top 10 by
   slicing an unreranked `k_frac` result.
2. Keep the high-D `k_frac` membership pass separate for purity. Ordering inside
   this set is irrelevant, but boundary membership is still approximate and
   must be validated/labeled as such.
3. Tile exact candidate reranking by a byte cap that includes the feature
   dimension: `rerank_rows * candidates * D * element_size * scratch_factor`.
   `block_elems/corpus_chunk` does not constrain this allocation.
4. Apply the same candidate/rerank contract to high-D `cross_knn()` for held-out
   projection; it currently has only a random-data brute-force test.
5. Cache map-independent high-D top-10 truth, high-D purity membership, density
   radii, centroid labels, and held-out query truth under full content keys.
   Only low-D work should repeat per map.
6. Accumulate metric numerators tile by tile instead of retaining global
   anchor-by-`k_frac` arrays when scale makes them large.

An explicit normalized-dot high-D metric may reduce cancellation because these
embeddings are unit norm (sampled 8M norms: mean 1.0, std about `1.4e-5`), but
changing from Euclidean-on-nearly-normalized vectors to explicit cosine is a
formula decision. If adopted, version it and validate against the intended fp64
reference; do not make it an undocumented speed trick.

### 4. Fix controller ownership and completion identity

`require_active_lease()` must prove that the current process owns or inherited
the lease, not merely observe that the global file is locked. Pass the inherited
lease FD explicitly (for example `BASEMAP_GPU_LEASE_FD`), verify its inode and
that it is open in the child, and register the in-process `GpuLease` FD for
direct controlled contexts.

The completion digest should also bind:

- full effective config hash/content;
- code commit and dirty status, or the scorer/trainer file hashes;
- declared input artifact/manifest hashes;
- outputs, cwd, argv, and relevant job resource policy.

Otherwise a changed config or scorer at the same path reuses an old done marker.

### 5. Enforce manifest content, not only manifest presence

At training admission, compare the actual graph size/hash to `graph_bytes` and
`graph_sha`, and compare the ordered actual shard hashes to
`data_shard_sha`. Keep the quick row fingerprint as a useful row-order check,
not as a substitute for the recorded full hashes.

This can avoid rehashing multi-GB artifacts on every seed by using a verified
content-addressed cache keyed by stable file identity, but the run manifest must
record which verified hash it trusted.

## Priorities for today

Work in this order. Do not interleave new scientific extensions.

### P0 — correct the status record and freeze launches

- Append a newest-first correction to `logs/topics/basemap.md`: R0.1 is narrowly
  reopened; the two bridge maps are uniform-edge fallback diagnostics; the
  reported slowdown was legacy/lazy fallback, not GPU-resident weighted CDF.
- Correct `guides/plan-basemap-100m.md` and `r1_8m/bridge.json` so no active
  agent consumes the false closure/attribution.
- Preserve the current artifacts and exact logs; do not mutate them into new
  evidence.

**Done when:** no current source of truth calls the bridge weighted or R0.1
closed.

### P1 — land the fail-closed execution contracts on CPU

- Reject weighted→uniform fallback, stamp the selected pipeline/semantics, and
  add `required_input_pipeline`.
- Fix lease ownership proof and controller content digests.
- Validate graph/shard hashes at admission.
- Add the missing tests listed below and run the full CPU suite.

**Done when:** all tests pass and each known silent-fallback/stale-lease case
fails before CUDA/model initialization.

### P2 — implement panel v2.2 with bounded memory and real ID-path validation

- Replace the `want_dist` gate with the split top-10/purity design or another
  design that preserves high-D FFR truth.
- Add a peak-byte estimator and stage timing/memory telemetry.
- Add a content-addressed high-D reference cache.
- Validate v2.2 against fp64/independent references at small scale and the real
  2M golden before using it at 8M.

**Done when:** the production ID path—not a distance-only test mode—meets the
registered recall tolerance, the 8M shape preflight fits the cap, and v2.2 emits
an honest per-metric exactness contract.

### P3 — run one short 8M admission canary

Use the exact bridge config: 8M mixed substrate, legacy kernel, h1024, 2D,
no-mid-near, weighted sampling, `pos_ratio=0.20`, batch 8192, v3 schedule. Run in
a fresh controller child.

The canary must record:

- selected pipeline = device;
- positive sampling = weighted-with-replacement;
- estimated and observed VRAM/RSS;
- steady-state updates/s after warmup;
- sampler, gather/transfer, and model-step phase timings.

Pre-register a conservative abort floor (200 updates/s is supported by the
available 8M/≤2M history). If it misses, profile; do not start 500k updates.

**Done when:** a durable canary manifest passes both semantic and throughput
admission.

### P4 — finish the two incomplete closure items

1. Extend the real-2M golden generator, not just its output. Store independent
   reference values, deltas, tolerances, per-metric pass, overall pass, peak
   memory, wall time, hashes, formula version, and clean commit. Validate purity
   and projection on a tractable but real reference subset.
2. Check in durable kNN-regressor cost evidence with index/add/load cost (or an
   explicit zero-build streamed-search contract), query cost, memory footprint,
   and end-to-end coordinate regression cost.
3. Retrain the 8M weighted bridge seeds 42 and 43 from clean subprocesses after
   the canary passes. Score them once through v2.2, alongside an A3 v2.2 rescore.

**Done when:** both bridge run manifests say device+weighted, exactly 500k v3
updates, meet the performance gate, and the checked evidence includes full
config/artifact/controller/panel provenance.

### P5 — close narrowly, then return to R1 interpretation

- Re-run CPU plus isolated CUDA regressions.
- Review the artifacts rather than self-certifying from the launcher.
- Append the corrected closure entry newest-first.
- Then report high-D and low-D purity numerators for R2 and decide whether
  `nomn+weighted` remains the recipe under `purity ≥ FFR > density`.

Do not use remaining time today for the 8M UMAP/stdcurve comparison, h2048,
3D, prompt transfer, self-growth, or a ≥30M run. They are downstream of this
closure and will be much cheaper once the performance gates/cache exist.

## Required regression tests

Add these before another unattended job:

### Sampler/path

- A toy weight vector with a large imbalance produces the expected sampled
  frequency, within tolerance, for every sampler advertised as weighted.
- A weighted request forced into legacy either remains statistically weighted
  or raises; it may never run uniformly.
- An 8M-shaped decision test with the bridge budget selects the declared path
  under mocked free-VRAM cases and fails when `required_input_pipeline` is not
  met.
- Run manifests record path and sampling semantics, not just the requested flag.

### Panel

- The current near-duplicate fp64 audit calls the same ID path used by FFR.
- A constructed top-10 boundary change alters FFR under the old fast path and
  passes under the corrected path.
- `cross_knn` receives the same adversarial coverage.
- A shape-only 8M test proves no rerank allocation exceeds the configured byte
  cap. Reducing total anchors must not be mistaken for bounding a tile.
- A real-2M golden checks values, deltas, tolerances, memory, and exactness for
  FFR, purity, density, and projection.

### Controller/manifest

- Process A holds the lease; unrelated process B without the inherited FD must
  be rejected. A true inherited child must pass.
- Changing config contents or scorer code with identical argv invalidates a
  done marker.
- Mutating the graph after manifest creation fails admission even when X is
  unchanged; mutating an unsampled data row/shard also fails.
- A failed golden job blocks bridge training in the correctness DAG.

### Performance

- A short real-pipeline canary checks a rate band keyed by hardware, model,
  batch, precision, and selected path. Keep broad enough tolerance for normal
  variance, but nowhere near a 7× drop.
- Persist rate windows (not only the final average), peak VRAM/RSS, GPU
  utilization, and phase timings so input starvation is distinguishable from
  model compute.

## Later performance work, after correctness is restored

Only profile these if the resident canary identifies them as the next limit:

- a two-level/hierarchical weighted CDF with a compact per-edge representation;
- an alias table for O(1) draws (note that int32 alias + fp32 probability is
  still 8 bytes/edge, so it is a speed optimization, not automatically a memory
  win);
- a tuned hybrid sampler for cases where X fits but edges/CDF do not;
- constant-weight uniform sampling only when the graph manifest proves weights
  are constant, as planned for the 150M uniform-k15 scale proof.

Do not substitute uniform sampling on fuzzy graphs merely for speed. The 2×2
shows that weighting changes FFR by about +0.068, so it is a scientific factor,
not an invisible systems choice.

For >8M scoring, the larger payoff is reference caching and streamed metric
accumulation. The current panel repeats map-independent high-D work and remains
O(anchors × corpus × dimension). Before 30M, measure/extrapolate each stage and
decide where an exact flat search remains affordable versus where a separately
validated ANN/reference design is required.

## Verification performed for this review

No GPU job was launched. Commands used `CUDA_VISIBLE_DEVICES=''`; the GPU was
left to the existing Latent Scope service.

```text
full repository CPU suite: 109 passed, 1 skipped, 5 warnings (120.49 s)

current production ID path on the test's near-duplicate data:
  mean top-15 recall vs fp64: 0.9639
  minimum row recall:         0.8000
  top-10 set changed:         6 / 24 rows

reranked path on same data:
  mean top-15 recall vs fp64: 1.0000
  minimum row recall:         1.0000

lease adversarial check:
  unrelated process held lease -> require_active_lease() incorrectly passed
```

Primary evidence inspected:

- `gsv:/data/latent-basemap/overnight/{run.log,summary.json}`
- `gsv:~/code/latent-basemap/experiments/results/r1_8m_bridge_*`
- `gsv:~/code/latent-basemap/experiments/evidence/{a3_rescore.json,r1_8m/bridge.json,r1_ablation_mn4/,r1_rescore/}`
- `gsv:/data/latent-basemap/closure/a3.{done,manifest}.json`
- historical resident 8M and current R1 200k/2M training logs under
  `gsv:/data/latent-basemap/{track1,r1_kernel,r1_kernel_2m_s43}/`

## Final handoff rule

The next closure statement should be generated from a small machine-checkable
gate summary. It should refuse `closed=true` unless all registered items point
to passing, content-bound artifacts and every training result's **actual**
pipeline/semantics match its declared recipe. Requested config is not execution
evidence.
