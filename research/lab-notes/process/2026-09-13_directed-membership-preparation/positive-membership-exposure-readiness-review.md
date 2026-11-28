# Positive membership and exposure: archival / implementation review

2026-09-13. CPU-only read-only audit of existing source, literature notes and receipts. No new card, graph, training, release, runtime or scorer modification. Root owns the next design and decision.

## Finding

**A fair modern DINO1536, fixed2M-support, half-radius3D comparison was not found in the inspected records. Fuzzy-positive training itself is emphatically not untested.** Earlier work contains real weighted sampling, a vacuous constant-weight test, a reviewed matched30M text comparison rejecting fuzzy sampling, and fuzzy-trained text3D models. None establishes the requested modern image-recipe comparison.

The current085 family uses directed binary fixed15 positives with uniform, without-replacement epoch permutations. Stored membership values are not consumed. Merely replacing its graph file with one called “fuzzy” would change the positive endpoint/multiplicity distribution but would **not** activate fuzzy-weight sampling. A fair new test must distinguish membership calculation, symmetrization, exposure law, and soft BCE targets.

## What actually ran

| Evidence | Actual treatment and result | Matching / limits |
|---|---|---|
| [July6 diagnosis](/home/enjalot/code/latent-labs/logs/process/2026-07-06_2m-cliff-diagnosis-uniform-weights.md) | 2M weighted-sampling probe recall10 .0149 vs .0146 control; every edge had the same1/k=.02 weight. | Vacuous membership test: uniform weights imply uniform probabilities. Not evidence that meaningful fuzzy exposure is ineffective. |
| [July6–8 follow-up](/home/enjalot/code/latent-labs/logs/process/2026-07-07_fidelity-scaling-law.md), [raw findings](/data/latent-basemap/fuzzy_findings.json) | Actual200K k50 fuzzy graph, weighted sampling; naive binary+midnear and probability+no-midnear runs showed severe clumping. At positive fraction.05, reported uniform/fuzzy recall10 .068/.106, density .533/.544. | Real early text-recipe evidence, not modern DINO or a pure membership-only isolation from graph support. The raw2M finding explicitly records fuzzy .05/10epochs vs uniform .20/60epochs: cannot treat this as matched. The later log's “+8% at2M” does not repair that provenance gap. |
| Same July scaling log | Actual2M fuzzy text recipe trained in2D/3D/5D, recall10 .0106/.0307/.0495. Later8M fuzzy+weighted/no-midnear ran about3h. | Confirms fuzzy3D training existed; dimensionality comparison lacks a matched uniform3D arm and differs in support, embedding, kernel/auxiliary recipe and dose. |
| [R0029/R0032 builder qualification](/data/latent-basemap/sandbox/card085-code/docs/WEIGHTED_GRAPH_VALIDATION.md) | Corrected30M weighted graph validated against reference fuzzy mathematics; actual zero-update weighted production-path canary. | Graph correctness and consumer admission, not a quality win. Original build had an offset/source-ID bug; v2 is the qualified artifact. Correct distances on approximate topology do not recover missing neighbors. |
| [R0030 result](/home/enjalot/code/latent-labs/basemap-100m/result-0030-2026-07-21.md), [accepted review](/home/enjalot/code/latent-labs/basemap-100m/review-0030-2026-07-21.md) | Genuine matched uniform versus fuzzy-weight-proportional positives, same738,221,242-edge symmetrized universe (732,603,326 retained-source edges),500K successful updates each, seed42, B8192, bf16, cosine schedule, binary targets, HostStreamEdgeSampler/deviceFP16. Both sample positives with replacement; weighted requested/effective false/false versus true/true. FFR .4569→.4557; TREC-COVID retention .3486238557→.3172205476, loss.0314033 exceeding.02220 guard. **Reject fuzzy**, reviewed. Total13,587.582GPU s; training4339.3/4349.7s. | Fair for its30M MiniLM2D tuple, not a fixed15 versus symmetrization comparison. Exact-duplicate cap applied to sources/negatives while original destinations remained; legacy kernel, positive fraction.05, different feature space/architecture generation/evaluation. Do not erase or rerun this as a novel general fuzzy test. |
| [July24 graph-semantics audit](/home/enjalot/code/latent-labs/logs/process/2026-07-24_duplicate-control-graph-semantics-scale-ladder.md), [R0042 result](/home/enjalot/code/latent-labs/basemap-100m/result-0042-2026-07-25.md) | Audit proposed four normalization/weight laws; R0042 actually isolated canonical destinations with source-uniform/neighbor-uniform sampling, weighted requested/effective false/false,500K updates. FFR delta−.0040, OOS−.0077, registered noninferiority passed. | A proposed factorial is not proof it ran. R0042 is a destination/canonicalization result, not weighted membership evidence. Graph degree, source strength and destination multiplicity remain distinct mechanisms. |
| [R0107 result](/home/enjalot/code/latent-labs/basemap-100m/result-0107-2026-07-30.md) |25M diverse Jina uses actual fuzzy-proportional uniform-envelope rejection. Float64 thresholds preserve tiny positive weights;33,782 edges below2^-24 carry about1e-12 total mass. | Genuine weighted consumer and numerical-tail precedent, not matched modern DINO3D evidence. Useful implementation warning, not a reason to replace the device sampler with this host path. |
| [R0265 mismatch log](/home/enjalot/code/latent-labs/logs/process/2026-08-14_r0265-sampler-mismatch.md) | Calibration exposed sampler-route mismatch; later correction used the uniform device route. | Actual execution stamps matter more than a graph filename or requested setting. Not a fuzzy/binary scientific comparison. |
| Image champion / Cards010,013,018,023,033 and069–085 | Historical image pipeline built fuzzy-symmetrized graph files, but champion consumes binary targets/unweighted positives.018 deliberately rebuilt directed30M fixed15 edges rather than reuse roughly51M symmetrized edges.023 half-radius/033 scale,073–085 negative policy, weights, auxiliary losses and history tests retain fixed15. Inspected card training JSON contained no positive `weighted_requested/effective:true` or probability-target treatment. | Existing fuzzy **topology** and fuzzy truth do not imply fuzzy membership exposure.010 is adaptive positive degree;013/023 change the low-dimensional radius-scaled kernel. Neither answers this question. No085 result is presumed; current085 is training after admission. |

Historical warnings should not be copied uncritically: recall@50 below recall@10 is not universally impossible when each recall uses a different truth-set size/denominator. The early logs' collapse interpretation also used tiny neighbor spacing, occupancy and renders; this review does not adopt the recall ordering alone as a valid modern gate. Likewise,19 negatives per positive follows fraction.05, not the old note's approximate “16”.

## What the modern code consumes

Read source: [core](/data/latent-basemap/sandbox/card085-code/basemap/pumap/parametric_umap/core.py), [device/host samplers](/data/latent-basemap/sandbox/card085-code/basemap/pumap/parametric_umap/datasets/edge_list_dataset.py), [085 configuration](/data/latent-basemap/sandbox/card085-code/experiments/sandbox/card085_common.py).

- `load_weights = positive_target_mode == 'probability' or weighted_edge_sampling`. In current binary/unweighted operation, graph weights are skipped at load and positives receive target1.
- `weighted_edge_sampling=True`, binary targets: weights determine positive **visit frequency**, not the BCE target. Device implementation constructs a float64 normalized cumulative sum and draws with replacement using float64 uniforms/searchsorted. At30M edges, below the400M per-batch threshold, it draws an entire epoch's index array. It is not a weighted permutation without replacement.
- `positive_target_mode='probability'`, unweighted sampling: positives are visited uniformly and receive stored fractional BCE labels. BCE includes both attraction and repulsion on that sampled pair. This is not equivalent to multiplying a binary positive loss by membership.
- Enabling both uses membership in exposure **and** in the label; that is a third objective, not a faithful default “UMAP fuzzy” toggle.
- Current positive uniform mode uses `randperm` without replacement. Constant weights in weighted mode are only *distributionally uniform* with replacement. Existing S0's “uniform-equivalent” test checks frequencies, not identical draws or optimizer trajectories.075/085 cannot silently serve as exact replacement-matched controls.
- Actual weighted-path telemetry must report requested/effective true and the actual sampler/residency; core rejects a weighted request on an unsupported fallback. CDF, graph ordering, RNG advancement, epoch boundaries and warm/reset state belong in identity/resume proofs. Existing085 fixed15/strict binary identity is intentionally incompatible with a new weighted experiment; do not edit it.

## Immutable neighbor information already available

[018 manifest](card018-data-manifest.json) binds the exact support reused by023/075/085. This audit rehashed both neighbor arrays and checked mmap headers:

| Artifact | Shape/dtype/bytes | SHA256 |
|---|---|---|
| `/data/latent-basemap/sandbox/dino-arrival-t0/knn_indices.npy` |2,000,000×15 int32;120,000,128 bytes | `14e7d021b88cae30b7f7c7eee10801acd8aac42645a2784a1bb187e3655523c9` |
| `/data/latent-basemap/sandbox/dino-arrival-t0/knn_dists.npy` |2,000,000×15 float32;120,000,128 bytes | `61a509665cb21a6d95519d5cbd05434aff24f0211fb8b0dd28a6e515eda460ad` |

Row order is the original draw, SHA `f067f3a844c389c81cb37e44aa30080c565c82acce80850dfc4964bb8ba4eb3a`; DINO1536 storedFP16 feature SHA `6e6894c2135057c89fe2ece3949c91845e6a5d3c076b51057dc88ffdee5a49be`.018 verified15 distinct nonself neighbors/row, finite nonnegative cosine distances, exclusions, and128-query exhaustive CPU recall15=1. Historical TF32 execution is not independently reconstructed. These are existing immutable neighbor records, not newly searched neighbors.

For membership, retain these stored **cosine** distances. Do not silently apply the kernel-radius transformation sqrt(2d), change k, or recompute distances under another precision. [Image graph builder](/data/latent-basemap/sandbox/card085-code/experiments/sandbox/image_map_pipeline.py) prepends self at distance0 and uses16 columns/n_neighbors16 for15 nonself neighbors. The placeholder `metric='euclidean'` is not permission to reinterpret its supplied precomputed distances. Pin local_connectivity1 and the exact implementation/version, sigma floor and tolerance: 15 versus16 changes the smooth-kNN target.

Directed membership is1 within rho and otherwise exp(−(d−rho)/sigma); fuzzy union is `p_ij+p_ji−p_ij*p_ji`. Reverse closure adds orientations but no new unordered neighbor pairs beyond the original directed graph's unordered support. It changes pair mass, especially mutual versus one-way pairs, and source/destination exposure. Calling this simply “more neighbors” obscures that distinction.

## Existing machinery and controls worth reusing

[build_weighted_graph.py](/data/latent-basemap/sandbox/card085-code/experiments/build_weighted_graph.py) implements reference smooth-kNN, explicit self-column convention, chunk/global row IDs, partitioned t-conorm, duplicate-key coalescing and content-bound phase receipts. Its general path recomputes distances from features; a future adapter using already stored distances must explicitly preserve their provenance rather than invoke that behavior accidentally.

Existing tests, inspected but not rerun/mutated in this audit:

- [test_weighted_graph.py](/data/latent-basemap/sandbox/card085-code/tests/test_weighted_graph.py): scipy t-conorm, partition invariance, reference UMAP membership, offset/global row-ID regression, full pipeline and zero-update production admission canary.
- [test_s0_admission.py](/data/latent-basemap/sandbox/card085-code/tests/test_s0_admission.py): weighted empirical frequency, constant weights, allzero/negative/nonfinite rejection.
- [test_gpu_resident.py](/data/latent-basemap/sandbox/card085-code/tests/test_gpu_resident.py): explicit uniform replacement route and probability targets; [test_p0_2_3_trainer.py](/data/latent-basemap/sandbox/card085-code/tests/test_p0_2_3_trainer.py): unsupported weighted fallback rejection.
- [test_round0030_sampling.py](/data/latent-basemap/sandbox/card085-code/tests/test_round0030_sampling.py): matched arm settings and genuine sampler canary; R0032/R0030 actual receipts supply historical device admission evidence. These are not new2M3D canary passes.

New release would still need finite/positive mass and zero-weight support audits, tiny-tail/CDF numerical checks, source/destination probability summaries, empirically sampled versus declared law, binary labels actually observed, full-state mid/epoch twins, wrong graph/weight/policy identity rejection, and full-support memory/throughput admission. No silent weight omission, normalization sweep or fallback.

## Smallest useful prospective design

First isolate **directed membership exposure**, avoiding simultaneous symmetrization and label changes. Two new matched60K constantLR1e-4 continuations from the fixed original023 parent, same existing2M support, directed15 endpoints, half radii, seed, legacy uniform negatives/base1/band1/cap4, optimizer reset and successful-step budget:

- A: all-one positive weights, **weighted CDF with replacement**, binary labels.
- B: directed smooth-kNN memberships, **the identical weighted CDF implementation**, binary labels.

A is required: old075/085 unweighted permutation is an external practical reference, not the exact sampling control. A/B tests concentration of positive exposure on existing neighbors; it does not by itself test fuzzy symmetrization or fresh training. No new k, adaptive degree, kernel radius or negative-policy change.

If root wants the whole fuzzy-union question in one bounded experiment, add C with t-conorm union memberships and the same weighted CDF/binary objective. C versus B measures the incremental symmetrization/pair-mass change; C versus A measures the practical combined policy. Fix successful updates and positive slots, report changed edge-count/epoch/checkpoint/RNG schedule rather than claiming all exposures matched. A separate uniform-on-union arm would be needed for a full topology×weight factorial; do not allocate it automatically.

Keep soft targets out of this initial comparison. They can be tested separately only if the membership-exposure result motivates it. Do not select an085 endpoint post hoc as parent, or call a60K continuation result evidence that fuzzy training works from random initialization. A fresh400K version is a different, much more expensive question. Root chooses quality gates/controls and confirmation after085; the exposed10660 queries/250K reference/1800 panel are development data, not independent seed replication.

## Cost and practical limits

Planning estimates, **not measured admission**:

- Neighbor search: incremental GPU0; reuse the rehashed240MB arrays. Existing018 binary/radius CPU prep was18.913s, not a measurement of fuzzy union construction.
- Membership from2M×15 stored distances: allocate roughly2–10 CPU minutes including reference-kernel warmup, validation and writes. Add roughly2–10 CPU minutes for sparse union/sort/hash if C is included. Use chunking and a bounded memory plan (target<=8GiB working RSS); these wall/RSS estimates require measurement before claiming readiness. No builder was run in this audit.
- Directed30M edges occupy about360MB as int32/int32/float32. Union is at most60M directed entries/about720MB raw; actual old image graph is around51M. Float64 CDF costs240MB directed or at most480MB union, plus transient draw/index arrays of comparable sizes at epoch initialization. Sparse conversion/sort peaks and full-epoch searchsorted overhead must be measured; weighted setup is not free.
- Recent085 preflight estimates7467.75s for400K fresh and1214.19s for60K finish provide scale references, not weighted timing. Plan1200–1500GPU s per60K arm, plus200–400s shared device admission/canaries/preflight/controller: **2600–3400s for A/B**, or **3800–4900s for A/B/C**. Add failed attempts and actual graph prep held under a lease; never truncate dose. If weighting pushes throughput or memory outside caps, STOP for root revision.
- Fresh400K A/B would be roughly15,000–18,000GPU s plus measured weighted preparation; an optional full60K finishing schedule adds more. Do not present continuation costs as fresh-training costs.
- CPU scoring/audit and disk staging count toward the wall deadline separately. Reuse existing root truth/reference assets; full103.8M reprojection, fresh truth and new embedding extraction are not included in this small experiment and need separate costing.

## Follow-up: direct modern-DINO consumption evidence and counterevidence

Read the root's [primary-literature follow-up](positive-graph-literature-followup-20260913.md). Damrich–Hamprecht2021 is **counterevidence to assuming fuzzy detail is intrinsically beneficial**: under the studied sampling, the effective objective largely favors binarized similarities. Its parametric degree-product expression assumes within-batch negatives; it cannot be applied unchanged to our global uniform-nonself negatives. Upstream parametric edge repetition changes positive exposure, not fractional BCE targets. A repeated finite edge schedule is also not automatically identical to our CDF-with-replacement implementation. Pin the upstream revision before claiming implementation equivalence. The prospective design above is an optional falsifiable exposure test, not a recommendation that fuzzy should win.

Direct CPU inspection of retained checkpoints strengthens the modern consumption finding beyond filenames or binary labels:

| Actual checkpoint | Literal execution fields | Saved model fields |
|---|---|---|
| `/data/latent-basemap/sandbox/dino-arrival-t0/champion-bs16k/ckpt/ckpt-epoch10.pt` | `DeviceEdgeSampler`, `pipeline_positive_sampling=uniform`, weighted requested/effective **false/false**, **device_int8** | DINO1536,2D,binary targets,rankW500K |
| `/data/latent-basemap/sandbox/card023-train/actual3d/ckpts/ckpt-step400000.pt` | `DeviceEdgeSampler`, uniform positives, weighted requested/effective **false/false**, deviceFP16 | DINO1536,3D,binary targets,rankW500K |
| `/data/latent-basemap/sandbox/card075-train/uniform/ckpts/ckpt-step60000.pt` | `DeviceEdgeSampler`, uniform positives, weighted requested/effective **false/false**, deviceFP16 | DINO1536,3D,binary targets,rankW0 |

`weighted_edge_sampling` is **not serialized in these inference model files**. Therefore model loading or binary-target metadata alone cannot prove whether weights were used historically; the checkpoint execution stamps supply that evidence here. The original DINO champion is also an int8/2D historical control, so its fuzzy endpoint universe versus later fixed15/FP16/3D heads is not a fair membership comparison.

An additional archive search found three executed-summary candidates in `/data/latent-basemap/sandbox/2m-knobs/`: `umap-md000-x2-fneg10-wes` (weighted sampling requested, quickFFR .33975453,1371.045s), `umap-md000-x2-fneg10-probt` (probability targets requested, .14467860,1372.306s), and `umap-md000-x2-core-wes` (band1/cap4/positive fraction.1 with weighted sampling requested, .37711503,1381.101s). All summaries explicitly bind **MiniLM2M,2D**,160326 horizon updates, the round0216 MiniLM substrate, not DINO. They demonstrate that these levers were tried in the kernel/fneg era and must not be described as globally novel. No retained epoch checkpoints were found in those three directories, so this audit does not elevate requested overrides to independently verified effective-sampler or successful-dose stamps. No matched modern-DINO positive-weight consumption evidence was found by this follow-up.

## Literature and disposition

Existing collected [UMAP true-loss note](/home/enjalot/code/latent-labs/research/markdowns/0199-umap-true-loss.md), [parametric UMAP note](/home/enjalot/code/latent-labs/research/markdowns/0026-parametric-umap.md), and archived reference-math tests motivate auditing the implemented sampler rather than trusting the written fuzzy objective. The true-loss note already corrects its older weighted-positive assumption for the current binary/uniform image pipeline. None predicts a quality win for this capped/radius-scaled neural objective. No new web research was performed.

Disposition: a modern directed-membership exposure test appears nonduplicate within the inspected receipts, with an optional separately interpretable union arm. Historical positive and negative results must remain in the rationale. Implementation machinery exists but its modern2M3D execution and cost are unvalidated. This review proposes no allocation or release.
