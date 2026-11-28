# 12M native-DINO basemap expansion — September 19, 2026

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-12m-20260919/`

The owner requested one selected 12M **basemap UMAP** training run, confirmed after distinguishing this task from clustering. The owner permits weekend GPU use and requests hourly watcher checks. This is a new bounded run; historical research costs and closed authority remain unchanged.

## Choice and scope

Expand the native-DINO1536 → 3D model from the seed 43, weak-teacher 0.01-after-18K endpoint at 60K. The earlier two-parent experiments found a 1.49–1.85 percentage-point local-neighbor recall gain for this delayed weak schedule while recovering some broader retention relative to constant weak supervision. These are exposed development results, not a fresh selection test or universal winner.

The new run trains on 12M MONET images, with 360,000 additional successful updates, AdamW learning rate 0.0003 and teacher coefficient 0.01 on shared training anchors. It starts from parent weights with a new optimizer/sampler/scaler, then preserves all new-run state across checkpoints every 6,000 updates. The existing 12M 15NN graph was built in frozen PCA768 space; the network consumes original normalized 1536D DINO vectors through a per-row int8 cache. This combines scale, graph and representation changes and is not an isolated coefficient ablation.

## Preparation and qualification

- 12,000,000 input identities, normalized vector range 0.999953–1.000047.
- 383,945 shared old/new training rows; every shared original vector matched exactly before teacher reuse. 367,850 anchors have at least one nonself shared neighbor. Broader teacher pairs remain within the shared population.
-Validation 196,459 and test 196,332 IDs exclude both new and parent training identities. These are not family-disjoint or guaranteed unseen by all historical research.
- 4,096 quantization canaries: minimum source cosine 0.999908; initial coordinate RMSE 0.01321 versus coordinate standard deviation 5.766, or 0.229% relative error.
-The 64-update GPU pilot passed with no overflow. Peak reserved 21,061,697,536 bytes (19.6 GiB); mean 31.19 ms per update. Exact same-batch save/reload continuation matched model, optimizer, scaler and sampler. Two extra proof updates are counted as qualification work; the retained 64-update checkpoint seeds production.
-Admission estimate including a 1.5× runtime factor and ten-minute tail: 17,443 seconds. Production cap 19,800 seconds (5.5 hours), below the broad 18-hour planning ceiling. Both GPU flock leases and the dated electricity admission policy are enforced.

## Runtime and artifacts

`gsv:basemap12m-train.service` is the bounded training service. Pilot and training have immutable release specifications binding source hashes. The active-stage receipt, progress, checkpoints, losses and accounting live under the asset root. Parent and source identities are bound in `gsv:/data2/latent-basemap-research/basemap-12m-20260919/prepare/result.json`.

On successful endpoint completion the worker exports 12M coordinates from the training cache and separate validation/test coordinates from original fp16 vectors. Coordinate export is not a quality verdict. Quantitative comparison remains pending; the candidate is not promoted to champion automatically.

`gsv:basemap12m-health.timer` checks once per hour and records local health receipts. It does not send agent pings, retry training or launch successors. It disables itself and closes this task's authority on a terminal training state. The old minute-cadence basemap watcher stays disabled. Fine-grained local training progress and runtime enforcement do not invoke agents. Weekday September 2–7 PM Eastern admission remains enforced; Saturday/Sunday are exempt.

## Follow-up

Compare frozen heldout geometry across the selected parent, the prior 12M PCA768 basemap and this endpoint, with source-space nearest-neighbor metrics and multiple neighborhood sizes. Report identity-only exclusion and graph/input changes. Publish checkpoint and coordinate manifests for visualization after validation; do not conflate this UMAP run with the previously delivered stable source-space cluster packs.

Launch: 2026-09-19T10:37:09.295506-04:00. Pilot-based endpoint estimate: 2026-09-19T13:49:14.602975-04:00.
