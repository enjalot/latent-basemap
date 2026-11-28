# Practical large-corpus demo — current direction

**Owner clarification:** 2026-09-05. The goal is a practical pipeline for visualizing very large corpora. Seed replication and establishing a publishable research method are lower priorities. This supersedes the default four-hour seed-replicate allocation in the [earlier review](../logs/process/2026-09-05_overnight-review-next-24h.md).

**Snapshot:** 2026-09-05 ~14:15 UTC. Reviewed runtime artifacts, overseer/runner terminal history, and the viewer's committed docs. This note records the enacted plan and recommendations; it does not dispatch work or change services.

## Enacted plan and actual progress

| Work | State at inspection | Practical purpose |
| --- | --- | --- |
| 2M-2D, 2M-3D and 4M-2D MONET CLIP models | Complete; each projected all 103,816,750 rows | Small trained model, large corpus deployment |
| 19,344,847-point interactive map | Audited, streaming and browsable | A usable near-term demo |
| 4M-3D CLIP | Training, epoch 10/11 at the latest log read; no final summary yet | Improve the 3D browsing layout |
| Anchored 4M + British Library update | Manifest and anchors prepared; no trained result yet | Add 1,080,814 foreign images and export BL-alone plus 20,425,661 pool+BL rows |
| cuML/cuVS UMAP on the same 4M CLIP rows | Script prepared, queued | Compare practical layout quality, fitting cost and transform behavior |
| SSCD-weighted 4M | Draw complete; graph/model pending | Spend a fixed training budget on more varied examples |
| Longer text chain | Approved; behind SSCD-4M | Exercise repeated updates, persistence and retention |
| exp-2c multiplicity | Approved after longer chain | Test whether paired image/text training improves joint placement |

Latest runner ordering: finish 4M-3D and project/evaluate it; short determinism check; BL image evolution; cuVS-4M; then the owner's explicit order **SSCD-4M → longer text chain → exp-2c**. Earlier overseer summaries place the short check differently; use the runner's actual dispatch record for final order. No full seed-replication campaign is needed to pick and deploy a useful model.

Two execution details matter:

- The BL manifest currently names **the 4M 2D checkpoint and its 2D anchors**, not the 4M-3D model now training. Its planned outputs will be 2D unless the runner explicitly selects the 3D checkpoint and rebuilds matching anchors/frame. A 3D BL-before/after demo needs that additional or revised run.
- The standing drain shell currently loops over Jina embedding only. DINOv2 scaling is mentioned in the backlog, but automatic progression to it is not implemented in the inspected drain script. Distinguish a backlog item from a scheduled executable stage.

## New results since the previous review

- **D3 disjoint probe evaluation landed.** On a 50K probe outside all compared training draws, recall@15: random **0.2134**, SSCD **0.2116**, ANN-rarity **0.1986**, publisher-index-rarity **0.1922**. This metric measures neighborhoods within the projected probe; it is distinct from new-to-existing-map reception. The observed SSCD/random gap is only 0.0018, so selecting varied training examples remains a sensible practical experiment. It is not proof of equal quality or better navigation.
- **The SSCD 4M draw is ready.** It retains the same 2,008,321-image base and adds 1,991,679 images with low SSCD nearest-neighbor similarity upweighted. Addition mean similarity is **0.3481**; 13,581,115 pool rows remain outside both the random and SSCD training unions. Training/evaluation will establish whether the sampling policy helps. This is still CLIP embedding geometry: SSCD selects rows, it does not replace CLIP vectors. NaNs are excluded from the weighted addition; record the eligibility difference from the random draw when interpreting the contrast.
- **A5 metadata was added to ten artifacts.** Useful progress toward reproducible builds, but do not equate a stamped manifest with complete provenance validation; the earlier review's scoring concerns should be resolved in their own receipts.
- **UMAP repeatability measurements landed.** Keep them as background tool characterization. They neither replicate the neural chain nor need to block demo delivery.

Sources: `gsv:/data/latent-basemap/sandbox/monet-probe-reception-holdout-20260905.json`, `gsv:/data2/monet/sscd-clip-4m/manifest.json`, `gsv:/data/latent-basemap/sandbox/a5-receipts-20260905.json`.

## The demo has become a pipeline

The viewer now has an audited 19.34M pack with bounded spatial streaming, byte-range row lookup, extraction/mining, aligned thumbnails and camera navigation. Recent changes prioritize nearby detail, stabilize level-of-detail transitions, keep X-ray/effector interactions usable and fix the atlas/hover representative-image mismatch.

The latest recorded browser movement check held 42–43 chunks and about 159–160 MiB of tracked resident resources. That is a sampled view, not total tab memory or a maximum. Point lookups were HTTP 206 responses no larger than 32 KiB. The viewer docs report 80 tests and a passing production build; software WebGL checks establish correctness, not device FPS. See `gsv:/home/enjalot/code/latent-scope-3d/docs/distance-stable-rendering.md` and `docs/monet-basemap-maps.md` in the same repo.

The **103.8M overview** counts every row while transferring only **192,583 bytes** for its four displayed PNG tiles. The complete small overview is 253,786 bytes. This is already a practical way to show the whole corpus while fetching detail as needed. It is an overview preview, not a completed full-corpus interactive pack. Remaining full-corpus work includes thumbnail coverage, spatial pack construction and scalable original-URL metadata (the current single-blob u32-offset format cannot exceed 4 GiB). Source: `gsv:/home/enjalot/code/latent-scope-3d/docs/streaming-horizons-and-104m.md`.

The owner's newest viewer instruction is to add **CLIP text search → thumbnail results → hover/highlight → camera focus/zoom on click**, and compare HF Spaces with the existing Modal + static frontend + GCP/CDN approach. That agent is investigating the retrieval backend and numeric hosting costs; search and cloud deployment are not yet complete. Avoid duplicating its infrastructure work or calling the feature deployed prematurely.

## How priorities change with this goal

1. **Ship a coherent searchable 19.34M release.** Keep one frozen model version, matching coordinates, index IDs, images and viewer assets. The most valuable next user-facing feature is moving from a text query to the right images and location. Search retrieves in CLIP space and highlights image coordinates; exp-2c is not required for that feature.
2. **Promote the 4M-3D candidate if it improves inspection.** Use targeted held-out quality, source/category coverage and the same navigation tour. Keep the known-good release available. A second full training seed is unnecessary unless the candidate shows an unexplained failure or unstable behavior that affects operations.
3. **Run the SSCD addition-policy comparison.** Judge useful visual variety, discovery of small groups and common-query neighborhoods per training hour. No improvement is also a useful answer: keep uniform sampling and simplify the pipeline.
4. **Complete the BL update and actual before/after browsing.** Check preservation of existing MONET neighborhoods, meaningful organization within BL, and working new-image placement. Concentration alone is not sufficient to diagnose failure, and reducing it alone is not sufficient to pass. For delivery, a paired navigation test and basic retention metrics are more valuable than a large publication-oriented control suite.
5. **Exercise rebuild/reload/resume and deployment.** These operational checks protect the pipeline. Benchmark cold/warm first useful render, search response time, search-to-camera time, bytes transferred and memory under movement. Record actual thumbnail/index build time and restart behavior. Do not require unrelated method claims to pass before shipping.

Keep the already-approved longer chain and exp-2c in their chosen order, but use their outcomes to decide capabilities: whether to accept another update or rebuild a map, and whether direct joint image/text placement is useful. Do not let them become prerequisites for searching the current image map.

## One important correction to the cuML comparison

The prepared `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/cuvs_4m_umap.py` hardcodes `transform_supported=False`. **cuML UMAP does expose `transform` for new points.** The local script has not measured it. For choosing a practical pipeline, retain the fitted reducer and test a small held-out batch: latency, quality, required training state/memory and save/reload. Record unsupported configurations or runtime errors if encountered; do not predeclare the feature absent. [NVIDIA's UMAP API](https://docs.nvidia.com/cuml/latest/api/generated/cuml.manifold.UMAP/#cuml.manifold.UMAP.transform)

The useful comparison is end-to-end cost and behavior at this hardware/data size. If cuML is better for a particular corpus or initial layout, it can be part of the pipeline. The observed fast neural projection and compact saved head remain useful regardless of whether a broad method-superiority argument succeeds.

Similarly, the short determinism script is a same-seed smoke check, not the four-hour seed replicate previously recommended. Bound actual optimizer steps before dispatch: its nominal `total_steps_estimate` is a schedule parameter, while `_max_train_steps` is the existing true cap. Save/reload coordinate consistency is the direct requirement for a frozen-map deployment; repeated full fitting need not be bitwise identical.
