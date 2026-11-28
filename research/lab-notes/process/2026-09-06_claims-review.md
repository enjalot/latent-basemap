# September 6 results review: practical progress and claims requiring correction

**Machine:** gsv
**Reviewed:** 2026-09-06, including the ratio sweep completed at 11:31 UTC.
**Assets:** independent graph/coordinate audit `gsv:/home/enjalot/code/latent-labs/logs/process/2026-09-06_claims-audit.json`; research artifacts `gsv:/data/latent-basemap/sandbox/`; viewer notes `gsv:/home/enjalot/code/latent-scope-3d/docs/text-navigation-prototype.md`.

The results strengthen the case for shipping a practical large-corpus viewer. They do not establish the proposed modality-gap mechanism, a headroom law, or an intrinsic determinism advantage over UMAP. These are corrections to interpretation and evaluation design, not reasons to require seed replication before demonstrating the existing frozen models.

This review inspected persisted results and training/scoring code, counted the six exp-2d graphs, and independently rescored image preservation on CPU. No training, queue changes, or messages to other sessions were issued. The audit JSON contains source hashes and exact counts. Research and viewer work continued during this review; delivery status below is a snapshot.

## 1. Joint image/text maps: real mixing, incorrect mechanism claim

The headline “the modality gap is a gauge artifact absorbed by per-point rho/sigma” is not established by exp-2d.

The graph builder explicitly allocates within-modality and cross-modality neighbors. It passes actual `1-cosine` distances into fuzzy graph construction; it does not replace them with rank distances. More decisively, the training log records **binary positive targets and uniform positive-edge sampling**. With those settings, the core does not load the fuzzy weights for training. Thus fuzzy normalization can affect which nonzero edges survive construction, but the rho/sigma weights do not govern their attraction strength in this run.

The persisted 8+8 main graph makes the distinction measurable: cross-modality edges are **49.884% of edge entries but only 0.1097% of total fuzzy weight**. Treating all surviving edges as uniform binary positives changes their relative contribution dramatically. A plausible explanation is the forced cross-modality quota plus binary training; attributing the result to fuzzy normalization absorbing a gauge is unsupported.

There is also an important graph-label mismatch. The builder initializes `drop_p` to every row's true partner. Only a nonempty holdout set changes that to exclude selected pairs alone. Consequently:

| Graph variant | Rows containing a direct partner in stratified kNN | Held-out rows containing a direct partner |
| --- | ---: | ---: |
| 8+8 main | 0 / 500,000 | no designated subset |
| 8+8 “holdout” | 319,508 / 500,000 | 0 / 50,000 |
| 12+4 main | 0 / 500,000 | no designated subset |
| 12+4 “holdout” | 288,173 / 500,000 | 0 / 50,000 |
| 10+6 main | 0 / 500,000 | no designated subset |
| 10+6 “holdout” | 306,816 / 500,000 | 0 / 50,000 |

The saved fuzzy graphs corroborate the absence of all direct partner edges in every main variant and of designated held-out partner edges in every holdout variant. The latter **allows more direct partner edges than the main graph**, not fewer. It cannot be described as taking the main graph and removing another 10% of its pair edges. Rename the variants or correct the intended construction before interpreting them as an ablation.

The 0.0542 held-out-pair adjacency versus 0.0615 training-pair adjacency is valid evidence of **withheld-edge recovery among training nodes**. Both endpoints remain in training and have other graph edges. The main model's 0.0526 adjacency despite excluding every direct partner is also useful evidence that direct partner attraction is unnecessary for some adjacency. Neither is a test of previously unseen captions or images passing through a frozen head. “Generalizes, not memorizes” should become “recovers some matched-pair adjacency without those direct training edges.”

A 77× comparison against exp-2c does not isolate a mechanism: exp-2c used a different encoder/preprocessing and graph recipe. Its low held-out-edge score can be reported, but that cross-experiment ratio is not a controlled causal result or evidence of novelty.

**Evidence:** `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/exp2d_stratified_knn.py` (partner exclusion and fuzzy construction); `gsv:/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/core.py` (weight-loading condition); `gsv:/data/latent-basemap/sandbox/logs/exp2d.log` (binary mode at 08:20 and 08:47); `gsv:/data/latent-basemap/sandbox/monet-neomme-2d-{relational,holdout,w12c4,w12c4-holdout,w10c6,w10c6-holdout}/` (graphs and scores).

## 2. Completed ratio sweep: no demonstrated operating point passes all criteria

The frontier JSON combines main-model image/mixing scores with the corresponding holdout-model pair score. That would not establish one deployable checkpoint passing all three gates even if a row were green. Evaluate all criteria on the same checkpoint.

For this review, each of the six checkpoints was rescored using an image-only cKDTree: the same seed-0 sample of 10,000 image queries, exactly 250 other image neighbors, and the stored within-image 15-neighbor truth. This also removes the original scorer's unverified assumption that 1,500 joint neighbors always include 250 images. On the three main maps, the correction is less than 0.0002 and changes no guard outcome.

The **holdout models themselves** give a consistent comparison:

| Within + cross quota | Held-out pair adjacency (gate ≥0.05) | Exact image FFR | Cost versus recorded 0.6371 baseline (gate ≤0.10) | Result |
| --- | ---: | ---: | ---: | --- |
| 8+8 | 0.0542 | 0.51132 | 0.12578 | image cost fails |
| 12+4 | 0.0319 | 0.55998 | 0.07712 | pair adjacency fails |
| 10+6 | 0.0427 | 0.53057 | 0.10653 | both fail |

All three pass the cross-modal mixing threshold. The result is a useful tradeoff curve, **not a tuned joint-map success yet**. Pair adjacency at 15 neighbors also is not synonymous with useful free-form text navigation: a prompt can have many legitimate matches distributed over the map.

The next decision-relevant check is an entirely excluded caption/image cohort, projected through the saved checkpoint without rebuilding its graph. Measure whether projected prompts reach occupied neighborhoods containing semantically useful images; compare with CLIP retrieval and the current image-only head. This can start with frozen inference, not another full seed run.

**Evidence:** `gsv:/data/latent-basemap/sandbox/exp2d-frontier.json`; `gsv:/data/latent-basemap/sandbox/run_exp2d_sweep.sh`; `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/exp2d_dilution_ffr.py`; independent audit JSON linked above. The audit retains the recorded image-only baseline, rather than retraining it.

## 3. Image adaptation: the strongest new pipeline result

The anchored update on the 4M CLIP 2D head improves BL own-truth FFR **0.1071 → 0.2721**, with member churn **0.0037** and member retention **0.7118 → 0.7137**. This supports adapting to the added corpus while largely preserving the existing map. Treat the small retention delta as retained quality, not a demonstrated quality improvement.

Two qualifications matter for the public account:

- The BL cohort was included in fine-tuning. This measures improved organization of the added training corpus, not generalization to an unseen BL cohort.
- “The update disperses the sinks” is only an aggregate result. Covers gain the most FFR (+0.3148) while their top-1%-cell mass rises **0.9844 → 1.0** and entropy falls **0.4126 → 0.3628**. Concentration is not sufficient evidence of bad neighborhood quality, and more spread is not automatically better.

The GPU reload note reports maximum coordinate difference **4.53e-5**, passing its 1e-4 tolerance. The earlier CPU-versus-GPU difference is not itself a broken checkpoint. However, the scorer reload-checks sampled old-member coordinates; its `first_image_mapstate` flag should not stand in for validation of a complete versioned image MapState with BL inputs, preprocessing, frame, and viewer assets. The existing image update is 2D; a 3D demo needs a corresponding 3D update.

**Evidence:** `gsv:/data/latent-basemap/sandbox/image-evolution-4m-bl-20260905/score.json`; `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/image_evo_score.py`.

## 4. Longer chain: stable repeated updates, no established headroom law

Four scheduled anchored updates now provide useful operational evidence. At MapState 4, mean T0 movement is **0.01664 of the fixed initial radius**, p95 **0.03944**; reload checks pass. The newly added cohort gains are **+0.0906, +0.1711, +0.0128** for updates 2–4. This particular sequence does not have monotonically diminishing gains. The code update also fails the planned +0.05 gain gate; “all gates pass” cannot describe the extended chain.

It does not establish that gain depends on corpus rather than chain position. Corpus, order, initial quality and tranche size change together: Bluesky has **800,000** rows; code has **250,000**. Code also occurs in the initial mixture (10% StarCoder), making familiarity a plausible explanation, not proof that the new code corpus is already fully absorbed or at a capacity boundary.

The proposed equation `gain ≈ 1 − frozen FFR` is not supported by the reported values. At the final state, code has numerical headroom 0.4719 and gain 0.0128; Bluesky has headroom 0.6916 and gain 0.1927. Gain divided by that headroom differs by roughly tenfold. Moreover, FFR=1 is not an established attainable ceiling, and final-state cumulative cohort gains are not the same quantity as individual update gains.

**Corrected claim:** “This scheduled chain preserved its frame through four updates; benefits varied substantially between incoming corpora. The code tranche improved little, so another update needs a measured quality reason.” For the practical pipeline this is enough to motivate selective updates. A reordered or matched-corpus control is only needed if the article wants the causal explanation.

**Evidence:** `gsv:/data/latent-basemap/sandbox/text-chain-longer-20260905/scoreboard.json`; `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/text_chain_continue.py`; `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/build_evolution_benchmark.py`.

## 5. 3D and draw policy: useful decisions, narrower claims

The CLIP experiments support trying 3D: the legacy scorer gives about **+0.054** across the three tested substrates. DINO's legacy result is **0.8257 → 0.8434**, about **+0.0177**. Thus a fixed universal 3D bonus is already contradicted. A ceiling explanation is plausible, but different encoder geometry is confounded with starting FFR. Do not present proportional headroom as a law. Do not compare legacy 3D scores with v2 2D scores, or rank semantic usefulness across encoders by their respective own-truth FFR alone.

On the common test sample outside both 4M unions, SSCD minus random deltas are **−0.0065 FFR, +0.0036 rare FFR, −0.0032 reception, −0.0085 rare reception**. There is no demonstrated practical advantage for the weighted draw on these measures. Uniform sampling is a sensible default. “Equivalent within sampling noise” requires uncertainty estimates or an equivalence analysis that the artifact does not contain. The actual evaluation uses a 200K test set and 8K queries, not all 13.58M eligible held-out rows.

Training-draw composition and displayed-corpus composition are distinct: when both heads project the same full 103.8M corpus, changing the training draw does not change which images the full map contains.

**Evidence:** `gsv:/data/latent-basemap/sandbox/monet-random-dino-2m-3d/RECEIPT.md`; `gsv:/data/latent-basemap/sandbox/growth-compare-20260905.json`; `gsv:/data/latent-basemap/sandbox/d2-rescore-20260905.json`.

## 6. cuML: retain the measured tradeoff, remove incorrect exclusions

The recorded 4M CLIP comparison is **420.1 seconds / 0.5127 v2 FFR** for cuML versus **12,480 seconds / about 0.7120** for the parametric champion. This is an informative as-run speed/quality tradeoff, not proof of the best achievable cuML quality at an equal time budget.

Three corrections are necessary:

1. **cuML UMAP has `transform`.** The experiment hardcodes `transform_supported: false` without testing it. [NVIDIA's UMAP documentation](https://docs.nvidia.com/cuml/latest/api/generated/cuml.manifold.UMAP/#cuml.manifold.UMAP.transform) explicitly provides transformation into the existing map. Record projection/reception as *unmeasured in this experiment*. The parametric case is compact feed-forward inference and controlled adaptation, not exclusive ability to project new points.
2. The 4M run used **brute-force kNN**. The 0.9988 ANN recall comes from a separate NN-descent build after fitting. It neither explains this fit nor establishes “ANN safe at dimension ≥512”; the proposed dimension curve also changes datasets/configurations.
3. A fixed-seed parametric repeat giving identical weights/coordinates does not establish an intrinsic zero-noise advantage over UMAP. The cuML 0.78 movement compares **different seeds**, while the CPU UMAP comparison has another randomness policy. Neither is matched to the fixed-seed neural test. Scalar churn distances cannot be causally decomposed into growth and randomness by subtracting one rerun distance per step. Remove “all parametric churn is growth response” and the 43–49% causal allocation.

There is no need to spend on seed replication to ship the current checkpoint. Demonstrate exact saved-model reuse, stable identities and bounded update movement. Those are the useful operational guarantees.

**Evidence:** `gsv:/data/latent-basemap/sandbox/cuvs-4m-20260905/manifest-s42.json`; `gsv:/data/latent-basemap/sandbox/cuvs-4m-20260905/churn-floor-512d.json`; `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/cuvs_4m_umap.py`; `gsv:/data/latent-basemap/sandbox/article2-churn-analysis-20260905.json`.

## 7. Demo implications and recommended next work

The local comparison at [gsv.local:5300](http://gsv.local:5300/?dataset=monet-clip-basemap-training-512) now has direct projection and exact image search. Its validated dataset is **2,008,321 images**, not the full 103.8M search index. At review time the API reported that release, projection reproduction error **7.63e-6**, and a lazily unloaded search index. Documented tests cover both actions and result identity.

The measured prototype has median **34.8 ms** for the full projection request and **5.7 ms** for both map heads. Search has median **133.3 ms** for exact search alone. Its full request uses a cached text embedding, so it is not a matched cold-query latency comparison. The prototype documentation candidly records a sparse, misplaced direct landing for “a red sports car.” A fast projection is not sufficient evidence of useful navigation. Retrieval-backed destinations are currently the stronger demo path.

The full-corpus CLIP projections exist. The full 104M game-pack build was still under active integration during this review; a source/thumbnail identity assertion had stopped the initial build. Do not equate coordinate files or a full-count overview with an audited, fully navigable 104M release. Let that identity check be resolved before release.

The observed compute queue was ratio sweep → CLIP-2M seed-43 → full-corpus DINO projections after download → DINO pool/6M ladder. Given the owner's practical priority, the recommended order is:

1. Finish the 104M pack and verify representative image identities, streamed navigation and search-to-map joins. This is largely a delivery/data task, not a reason for a larger training run.
2. Evaluate held-out text navigation with existing checkpoints. Establish whether a joint head improves useful destinations before allocating more GPU to it. Correct the graph variant semantics first if training another comparison.
3. If the demo should show map evolution, adapt the chosen **3D** image head and show saved before/after views. Include an unseen BL subset and check both neighborhood preservation and visual usability.
4. Finish the already-prepared DINO projection/reception comparison when its column lands. Promote a larger DINO training run only if the encoder produces a visibly better browsing experience or the comparison identifies a capacity limitation worth addressing.

A CLIP seed twin is optional supporting research, not the default filler ahead of those deliverables. The public story already has substance: train on a manageable subset, place a much larger corpus cheaply, browse it, and selectively update the map with measured movement. None of that requires a universal headroom law or a proven modality-gap mechanism.
