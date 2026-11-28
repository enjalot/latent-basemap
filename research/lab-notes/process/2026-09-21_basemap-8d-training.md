# 2M and 12M eight-dimensional basemaps — September 21, 2026

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-8d-20260921/`

Owner requested 8D training at 2M and 12M, plus scoring of both and the completed September 19 12M 3D run. Two bounded, chained GPU runs and independent CPU scoring are installed. No wider experiment sweep is authorized.

## Recipe

The 2M arm starts from the balanced native-DINO1536 → 3D, seed43, weak-teacher-after-18K parent at 60K. All hidden weights and the first three output rows are preserved. Five additional output rows start with independent normal weights (standard deviation 0.0001), with zero extra biases. This avoids permanently inactive extra coordinates from all-zero output initialization. AdamW starts fresh at learning rate 0.0003; weak teacher coefficient is 0.01. The 2M arm has 60,000 additional successful updates. The 12M arm starts from its completed 8D checkpoint, resets AdamW/scaler/sampler for the new scale, and runs 360,000 additional successful updates. Within an arm, every continuation restores the optimizer, scaler and generator exactly.

The 3D teacher still supplies scalar pair-distance targets; the student distances use all eight dimensions. This is an 8D extension of the weak-supervision recipe, not an independently fitted native 8D teacher. It can therefore inherit geometric constraints from the 3D teacher. Effective coordinate rank is part of scoring to expose dimension collapse.

The original 2M neighbor graph and existing 12M PCA768 neighbor graph are reused. Network inputs remain normalized native1536D DINO vectors via qualified per-row int8 caches. At 12M, teacher replay is restricted to shared old/new training IDs. The comparison changes training history, dimension and sample population; it is not a causal dimensionality ablation.

## Evaluation and current baseline

CPU scoring uses exact normalized source-DINO cosine neighbors and exact map Euclidean neighbors. The frozen shared panel comprises 100,000 test references and 2,048 validation queries, excluding both training populations. The truth and map searches have eight independently recomputed numerical spot checks. Query-bootstrap intervals and per-query arrays are retained. This is a heldout-reference screen, not full-training-corpus reception, and it has identity exclusions rather than family exclusions.

Completed 12M 3D scores:

| Metric | Value |
|---|---:|
| Recall@15 | 0.3328 |
| Recall@50 | 0.4098 |
| Recall@150 | 0.4209 |
| Source top15 retained within map1000 | 0.8554 |
| Pair-distance Spearman | 0.1685 |
| Effective coordinate rank | 2.96 |

The two 8D scores are pending training. The shared report is `gsv:/data2/latent-basemap-research/basemap-8d-20260921/evaluation/report.md`; machine-readable results are beside it. Each arm triggers its own CPU scorer after coordinate export. CPU scoring does not gate the next GPU arm.

## Qualification and operation

The initial launch failed before training because a local `queue.py` shadowed Python's standard-library module during the Torch import. It was renamed to `gpu_queue.py`; original source, release and failure receipts are retained under `gsv:/data2/latent-basemap-research/basemap-8d-20260921/incidents/import-shadow/`. No training updates occurred in the failed attempt, and its elapsed time remains in the GPU-stage ledger.

The corrected 2M 64-update pilot passed finite-loss/gradient, quantization, memory and exact continuation checks. It retained all 64 useful updates; two extra same-batch proof updates are separately noted. Production has resumed exactly from that checkpoint and is advancing. Pilot mean update time is approximately 30.7 ms.

Training runs in bounded segments (normally 6,000 updates), releasing both GPU flock leases at each boundary. Segment releases bind code hashes. Maximum cumulative GPU-stage time is 10 hours; the task authority expires after three days. CPU workers have independent three-hour limits. Daily electricity admission checks reject segments overlapping September weekday 2–7 PM Eastern; short remaining windows use smaller checkpoint segments. A persistent 7:05 PM Eastern timer resumes only this authorized queue. Weekend work is allowed.

Hourly local health receipts produce no agent pings. The health and evening timers disable themselves once all three scores are present. They do not blindly retry failed workers. Completed stages, failed stages and the previous September 19 program have separate accounting. The old minute-cadence watcher remains disabled.

Relevant services: `gsv:basemap8d-queue.service`, `gsv:basemap8d-health.timer`, `gsv:basemap8d-wake.timer`, and independent `gsv:basemap8d-score-<arm>.service` workers.

## Remaining work

The queue must finish 2M and 12M training, export training/validation/test coordinates, and complete the two remaining matched scores. Review quantitative gains and effective rank before promoting either model. Semantic quality, full-corpus reception and family-disjoint confirmation are not established by this screen.

## September 22 — evaluation scope correction

Both GPU arms and their reduced matched heldout screen completed September21. On owner review, the earlier statement that all scoring was finished was too broad: the established full metric battery had not run. Panel heldout FFR@0.1% was present under the source15-in-map100 label; full-training-population FFR and the oracle regressor comparison were missing. A bounded CPU-only full-population reception follow-up is now running, with no GPU work or restart of old research authority. Results and the detailed dimensionality audit are at `gsv:/data2/latent-basemap-research/basemap-8d-20260921/evaluation-extended/`.

The 12M 8D covariance spectrum has 98.16% of variance in its first three principal directions, but all eight eigenvalues are nonzero. Removing the smaller five directions lowers heldout recall@15 from33.96% to33.21%. Global covariance entropy rank3.23 is therefore not evidence that the extra coordinates are useless, nor an intrinsic-dimensionality estimate. The 3D warm start and 3D teacher-distance objective are confounds for interpreting the capacity of an independently trained8D model.
