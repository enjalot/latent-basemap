# Handoff: eight-hour text chain, then a 4M SigLIP2 image model

**2026-09-05 cost-review update:** the owner is considering shipped MONET CLIP in place of the SigLIP2 image phase. The [CLIP cost comparison](plan-monet-clip-demo-cost.md) recommends that route: the entire local 19.34M pool is already embedded, with a 7–13h estimated 4M-model demo phase versus 22–31h for SigLIP2. This is a decision update, not a live queue mutation. The text-chain window is unchanged; preserve the original SigLIP2 plan below as the comparison.

**Owner decision:** 2026-09-04. **Status:** ready for overseer pickup; this document does not enqueue or launch jobs.

Spend at most eight elapsed hours on a focused, persisted text update chain. Then give the GPU to one 4M MONET/SigLIP2 map model and project the available approximately 20M image pool through that frozen model. This supersedes the earlier [48-hour Jina allocation](../logs/process/2026-09-04_basemap-public-preview-allocation.md). The image phase is the next priority even if the text chain fails or remains incomplete.

The two deliverables answer different questions: can an updated model survive another update with useful quality and controlled movement; and can a deployable image projection organize substantially more images than it trained on? A text-chain result does not establish image-update stability. The image demo does not require that stronger claim.

## Queue and ownership

1. Finish the already-running SigLIP2 raw/centered comparison and preserve its checkpoints. At pickup, inspect actual service state and results; the observation below is a snapshot.
2. Reserve a contiguous **eight-hour wall-clock window** for the text chain, beginning when its GPU slot is handed over. Record start and hard deadline in UTC. Preparation after that start counts against the window. Useful CPU-only preparation beforehand is welcome.
3. At completion or the deadline, hand the GPU to the image plan. Finish a safe checkpoint before releasing it; implement a deadline watchdog/checkpoint policy so this does not become an open-ended extension.
4. Deprioritize the background Jina embed backlog at a shard boundary while these jobs own the slot. Use the existing sandbox GPU lock and service conventions. Do not kill the active SigLIP2 training process to begin this plan.

The overseer should record actual queue order, start/deadline, stage status, artifact paths, and next action in the run receipt and basemap topic log. CPU image-manifest preparation and viewer work can proceed during the text window with bounded RAM and threads; no second GPU workload should compete with the chain.

**Deferred:** the wider Jina flagship, a new architecture/dose sweep, NeoMME bridge experiments, image chained adaptation, and the full multi-baseline text validation campaign. These remain research work, not prerequisites for the scoped preview.

## A. Focused text chain

### Exact sequence

Use the existing MiniLM D384 S0 checkpoint at `gsv:/data/latent-basemap/sandbox/evolbench-S0/champion-bs16k/model.pt`. Reuse it; rebuilding T0 consumed 3.24 hours historically and would spend the wrong part of this window.

The following array sizes were checked on disk. Stage names below deliberately differ from historical S1/S2/S3 names to avoid confusing arrival order with old cumulative snapshots.

| Stage | Arrival and operation | Cumulative rows |
| --- | --- | ---: |
| Base | Load T0, persist and reload MapState_0 | 4,000,000 |
| Ordinary A | Transform evolbench/T1 with reloaded MapState_0 | 4,800,000 |
| OOD A | Add evolbench/T3 (Reddit); anchored update from MapState_0; save/reload MapState_1 | 5,600,000 |
| Ordinary B | Transform evolbench/T2 with reloaded MapState_1 | 6,400,000 |
| OOD B | Add evolbench-ood-ca/T3; anchored update from reloaded MapState_1; save/reload MapState_2 | 7,200,000 |

Tranches live under `gsv:/data/latent-basemap/substrates/`. Persist a resolved manifest with ordered row identities, tranche hashes, and exact cumulative membership before graph construction. Both OOD cohorts remain present in the final training set and evaluation. Check tranche overlap from provenance, rather than assuming that directory boundaries prove disjointness.

Use seed 42, fp16 substrate, λ=0.02, batch size 16,384, anchor fraction 0.05, anchor holdout fraction 0.10, and an explicit **140,000 optimizer-step cap per update**, matching the prior successful λ arms' budget. Preserve the checkpoint's remaining recipe and report actual steps/exposure. Anchor the previously visible cumulative population to its immediately preceding live layout, retaining a fixed T0 reference cohort throughout.

This is an inference-state continuation: weights, preprocessing, and frame survive the save/reload. Explicitly record whether optimizer state resets, as the existing warm-start harness does; do not describe that as an exact continuation of the optimizer trajectory.

### Readiness work and gates

- Generalize the anchored runner to explicit ordered stage inputs. Its current `_load_S3()` concatenates T0/T1/T2/T3; that is **not** this first update's 5.6M corpus. Existing Reddit and CA 6.4M graphs are not interchangeable with either new cumulative graph. Build or reuse only artifacts whose exact membership and order match.
- Use `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/mapstate.py`, with a fresh-process reload of every state. Reconstruct preprocessing from saved state and raw reference inputs, rather than supplying an already-preprocessed array as the only test. Require maximum native-coordinate error ≤1e-4.
- Run a short two-update dry run before the full chain. Assert that update 2's loaded weight hash equals update 1's saved hash, that both updates change weights, and that both reloaded models transform subsequent arrivals.
- Use the shared rigid-frame implementation for scoring and export. Test rotation/translation recovery; no scale fit. Compare every stage to the same fixed T0 frame, not successively aligned and rescaled frames.
- Save full resolved configuration, preprocessing values, source commit, input/output hashes, graph provenance, parent-state hash, and timing. Include step cap and anchor settings in cache identity; the older generation key omits some of these.
- Keep an int8 100K-row reload check separate if it fits. Its absence or failure does not turn the fp16 chain into an int8 result.

Correction to the original [centerpiece card](../../latent-basemap/cards/chained-growth-centerpiece.md): earlier λ experiments already warm-started from S0 model weights. The missing evidence is chaining **from a persisted updated model**, not the first use of model weights rather than coordinates. The card is the full-program reference; this owner-approved eight-hour scope is a narrower experiment.

### Eight-hour allocation and cutoffs

| Elapsed time | Work and expected receipt |
| --- | --- |
| 0–1h | Resolve inputs, verify base reload, lock metrics/config, estimate graph time |
| 1–2h | Two-update dry run and cumulative-graph preparation |
| 2–5h | Both full anchored updates, stage transforms, state reload receipts |
| 5–7h | Frozen comparison, cohort quality, movement and reception evaluation |
| 7–8h | Export the timeline, write the result and limitations, hand over GPU |

The historical 6.4M λ=0.02 arms took 2,541 and 2,562 seconds of training each, about 42–43 minutes. Two training calls are plausibly 1.5–2 GPU hours; graph construction, integration, scoring and export explain the larger window. New corpus sizes and the new harness make this an estimate, not a measured end-to-end duration.

At H2, if the persistence/frame dry run is still failing, stop expanding scope: write the failure receipt and switch to images early. If graph timing predicts that both updates and scoring cannot finish by H7, report the achievable partial result and release the GPU rather than silently shrinking the population or loosening thresholds. At H5 prioritize evaluation of completed states over another long training attempt. A one-update artifact is useful but is not a successful chain.

### Evidence to collect

The mandatory control is MapState_0 frozen across the **same** arrival timeline. Also compare OOD B immediately before and after update 2 using MapState_1, so a gain inherited from update 1 is not mistaken for second-update benefit.

Before execution, persist metric definitions and the following inherited predictions. Report numbers and margins even when predictions fail:

| Measurement | Criterion or reporting requirement |
| --- | --- |
| Reload and lineage | All three states reload within 1e-4; parent hashes prove update-from-update |
| OOD quality | Each active OOD cohort gains ≥0.08 absolute FFR over frozen MapState_0; also report gain over the immediately preceding model |
| Second-update consistency | Ratio of second to first OOD gain over the same frozen control lies in [0.7, 1.3]; undefined/nonpositive denominators cannot pass |
| Anchor generalization | Mean holdout-anchor displacement ≤1.5× active-anchor displacement, at each update |
| Cumulative T0 movement | After update 2 ≤2× after update 1, with a fixed T0 normalization and rigid frame |
| Retention | FFR and neighbor churn on T0, ordinary arrivals, and the earlier Reddit cohort at every stage; expose regressions separately |
| Reception | Previously unseen queries' recall@15 into an explicitly fixed existing-map reference set, before adaptation; save query/reference IDs and exact high-dimensional truth |
| Latency | Separate load, preprocessing, graph, training, transform, alignment, save/reload and export times; report total elapsed time including waits |

Use `quick_ffr_v2` at 0.1% with each cohort's exact k15 truth, keeping cohort membership and truth fixed across models. FFR within a cohort and reception into the existing map are distinct measurements. For movement, register a fixed T0 p90-radius denominator in the scoped receipt and label this normalization explicitly; the draft card's undefined “frame diameter” must not drift between stages. Record raw displacement as well. Handle zero denominators explicitly rather than adding an unreported epsilon.

This scope adds two conservative **preview acceptance rules**, to be frozen before scoring: no retained cohort loses more than 0.02 absolute FFR relative to its pre-update value; and no state/reception evidence is omitted from the viewer because it looks unfavorable. The 0.02 tolerance is a proposed product tolerance, not an established noise floor. A failure leaves a valid experiment with a narrower demo claim, not permission to tune until it passes.

If a trigger is already implemented, freeze its detector/threshold and save each decision. The original FPR ≤0.05 prediction requires at least 20 no-shift batches. If that validation cannot fit, make the two update points explicitly scheduled and call the result a **scheduled chain**, not a validated autonomous trigger service.

The full card's reception ≥0.6× fresh-fit criterion requires a matched fresh-fit control. Historical 6.4M full training took 5.21 hours per fit. Do not put full retrains, fixed-seed UMAP rerun pairs, or reduced AlignedUMAP on the eight-hour critical path. Reuse only exactly matched controls; otherwise mark the fresh-fit-relative criterion **not evaluated**. Optional cheap controls cannot establish a completed full-baseline campaign.

Deliver a machine-readable result, three MapStates, stage coordinates, timing/lineage receipts, and a browser timeline using the shared frame. Label results “single-seed focused chain” and distinguish completed gates, failed predictions and untested comparisons. Two successful updates provide concrete provisional evidence, not a general proof of indefinite stability.

## B. One 4M MONET/SigLIP2 model, then the approximately 20M image demo

### Available data and the main cost

Snapshot checked 2026-09-04:

| Asset | Observed state |
| --- | --- |
| `gsv:/data2/monet/pool-20m/manifest.json` | **19,344,847 rows**, 2,015 shards; precomputed CLIP features are not SigLIP2 features |
| `gsv:/data2/monet/pool-20m-thumbs256/manifest.json` | All 2,015 thumbnail shards done; 21,715 failed decodes recorded across shards |
| `gsv:/data2/monet/siglip-random-2m/manifest.json` | **2,008,321** embedded rows, D1152, `google/siglip2-so400m-patch16-256` |
| `gsv:/data/latent-basemap/sandbox/logs/pplan-siglip.log` | Raw map complete; centered twin training started; check live completion before selection |

The “20M” target means the available pool, with the exact valid/projected count visible in the demo. Join thumbnail failures to the pool IDs before deciding the final count; do not simply subtract a shard-level aggregate from a row-level selection. More downloading just to round 19.34M to 20M is not the priority.

The remaining **17,336,526** pool rows lack the existing 2M SigLIP2 cache, assuming all cached rows join correctly. They must pass through the image encoder before the map head can project them. Reusing CLIP/DINO vectors with a SigLIP2 head is invalid.

Production `siglip-embed.log` shows a run starting at `resume@0` and sustaining approximately **302–307 images/s** including its data loop. At 304/s, the additional 1,991,679 training images take ~1.82 hours and the remaining 15,344,847 pool images take ~14.02 hours. These are throughput extrapolations, excluding repairs, invalid-row replacement and stalls. Fix resumed progress rates to use newly processed rows / elapsed time; the current implementation's absolute-row numerator overstates speed after a nonzero resume.

### Training substrate and model choice

1. Pin the exact SigLIP2 model/processor revision, normalization and image preprocessing. Recover the cached revision where possible; verify sampled cache rows against it before reuse.
2. Freeze row identity using MONET ID plus source shard/local row and the original pool manifest. The pool's construction order is not safely reproducible from a fresh download. Join the existing 2M by provenance, not a guessed ordinal offset.
3. Target **4,000,000 valid training images**: nest the valid existing 2M and add a deterministic sample from the remaining pool. Freeze seed, selection algorithm and source proportions. Document that the old 2M draw sampled shards, so the nested 4M is not automatically a uniform image-level draw. Replace failed decodes explicitly; write a validity mask and exclusion counts. The old embedder substitutes black images on failures without recording them; do not carry this behavior into the larger run.
4. Reserve separate validation and final evaluation IDs outside the entire 4M training union before model selection. Repair the encoder-spaces reception sampling to exclude every training draw being compared. Keep source/duplicate-cluster diagnostics alongside exact row disjointness.
5. Finish the 2M raw/centered comparison, rescore with persisted v2 truth/receipts, and choose **one** geometry before 4M training. Default to raw unless centered improves validation reception/visual organization without a material regression on common raw-SigLIP semantic truth. A larger centered FFR measured against centered truth alone cannot decide this. If centered wins, fit the mean on the 4M training set only, save it, and freeze it for all later projections.
6. Use the established champion image recipe: x4 exposure, h2048 residual bottleneck, existing default neck, batch 16,384, seed 42, md000/tanh-gamma4, pos_ratio 0.10, fneg1. Resolve the full config from the working image pipeline into the receipt. Set rank-negative window to 25% of training N (1M at 4M); record that the old SigLIP2 run used 500,000 rather than exactly 25% of 2,008,321. Keep the current 2M checkpoint as a fallback.

The image pipeline and embedder currently contain dataset-specific assumptions. Add explicit manifest-based 4M and pool-streaming support and resumable chunk receipts before the full job. Do not assume changing a directory name creates a working 20M pipeline.

Build the kNN/fuzzy graph on **4M only**. A 20M training graph is unnecessary for this demo. Four million D1152 vectors occupy ~9.22 GB in fp16 (~18.43 GB fp32), leaving other GPU memory requirements to the canary. A full pool fp32 embedding array is ~89 GB; stream or memory-map it without full-size normalization/copy operations. The 2D coordinates themselves are only ~155 MB in float32.

### Execution budget after the text slot

| Phase | Planning allowance | Gate |
| --- | --- | --- |
| Encode added training rows | 2–3h | Fresh 100K-row end-to-end canary; finite normalized vectors, correct IDs, decode accounting and resumability |
| 4M graph and one x4 model | 4–6h | Memory/step-rate canary, then complete the declared exposure budget with checkpoints |
| Evaluate and release first viewer | 1–2h | Held-out projection quality, matching images/coordinates, reloadable model, working interaction |
| Encode/project remaining pool | 14–18h at observed rate | Stream chunks with fixed model/preprocessing; restart without duplicate/missing IDs |
| Final export and checks | 1–2h | Exact count, query-to-image linkage, browser performance and evidence panel |

**Image total: roughly 22–31 hours after pickup**, with roughly 7–11 hours to the first evaluated 4M-trained preview. These are working allowances, not measured 4M runtimes. The raw 2M map's training took 6,240 seconds (~1.73h), making ~3.5h a first linear estimate for 4M training alone. Graph scaling and the doubled rank-negative window require measurement. Replace these estimates after the 100K embedding and training canaries; report a revised completion time rather than hiding overruns. Together with the eight-hour text slot this can plausibly fit the next two days, but the completion of the in-flight twin and any repairs add time.

If full-pool throughput falls below 200 images/s, the remaining 15.34M alone takes over 21 hours. Keep shipping verified projection chunks and report the new ETA. Protect a working preview before spending another day on encoding.

### Evaluation and demo acceptance

- Evaluate the 2M fallback and new 4M model on the **same held-out image IDs**, excluded from both training sets. Save query IDs, fixed reference IDs, truth method, v2 scoring version and preprocessing hashes. Report member vs unseen quality separately and by major MONET source. Never promote the legacy raw 0.73094 FFR to a v2 claim.
- Compute both held-out internal-neighborhood quality and unseen-to-existing-map reception. Use a fixed, tractable reference population with streamed exact high-dimensional truth; a sampled reference must be labeled as such. Do not call probe-to-probe recall evidence of successful insertion into all 19.34M points.
- Proposed product gate, frozen before final scoring: the 4M model's held-out FFR and reception recall@15 must each be within 0.02 absolute of the 2M fallback or better, with no nonfinite/collapsed output or row/image mismatch. This is a demo regression tolerance, not a claim of statistical superiority. Show visual/source diagnostics even when aggregate metrics pass.
- Save model, preprocessing, manifests, sampled reload receipt and coordinates before large projection. Use this **same frozen model** for successive releases (e.g. initial subset, 8M, full valid pool). Verify unchanged IDs retain their coordinates within serialization tolerance. That demonstrates stable frozen projection; it does not test adaptation of image weights.
- Text search should encode a query with the matching SigLIP2 text tower, retrieve images in the aligned embedding space, and highlight those images' map coordinates. Validate it on the actual map corpus and save a small repeatable query suite. The existing 1,000 caption-pair retrieval result is only a prototype check; do not imply that passing text directly through the image-trained 2D head is validated.
- Extend the existing viewer with density/level-of-detail rendering, thumbnail loading on demand, source labels, and enough curated navigable regions to make a coherent public tour. Keep coordinate metadata separate from thumbnail payloads. Check desktop/mobile loading, pan/zoom, image identity, query highlighting and sampled thumbnail failures on `gsv.local`.

If 4M fails its gate, publish the validated 2M model with accurately labeled training size while investigating the 4M failure. Its full-pool projections still require unseen-quality evaluation. If the pool is only partially encoded by preview time, show the exact completed count and continue the same frozen-map expansion.

## Deliverables and reporting

Use new, isolated output directories, suggested `gsv:/data/latent-basemap/sandbox/text-chain-focused-20260904/` and `gsv:/data/latent-basemap/sandbox/monet-siglip-4m-demo-20260904/`. Keep heavyweight embeddings under `gsv:/data2/monet/`. Never overwrite the accepted 2M checkpoints or historical comparison receipts.

The overseer handoff is complete when it records: text result and all tested/untested predictions; image training manifest/checkpoint; actual projected count; held-out evaluation; timings and revised ETA if partial; working viewer URL; and the next queued operation. Update the [Moonshine decision article](http://gsv.local:5194/series-00-decision) from these results so its budget and claims follow this allocation. Keep the existing series available throughout.

Public framing: “A compact learned projection organizes approximately 20M images after training on 4M, with held-out quality measured. Separately, we tested two successive persisted text-map updates and report the quality/movement tradeoff.” Replace those numbers and verbs with the completed results. Fast static mapping and out-of-sample transforms also exist in conventional UMAP tooling; the value under test is deployable projection plus a measured path toward evolving maps, not exclusive possession of transform or a claim that neural training is always faster.

### Suggested message to the overseer

> Please pick up `gsv:/home/enjalot/code/latent-labs/guides/plan-basemap-chain-and-image-demo.md`. Owner priority is a hard eight-hour focused MiniLM chain using the existing 4M S0 head, two persisted anchored updates (Reddit then CA), frozen control, and honest pass/fail reporting. Then move to one 4M MONET/SigLIP2 model and stream projection of the available ~20M image pool. The actual pool has 19,344,847 rows before validity filtering; most still need SigLIP2 encoding. Defer the wider Jina run and full baseline campaign. Preserve the in-flight centered SigLIP2 result, record the text start/deadline, and report canary-based image timing and the first working preview URL.
