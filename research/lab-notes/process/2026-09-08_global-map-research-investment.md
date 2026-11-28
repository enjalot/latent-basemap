# Global-map program review and the next GPU investment

**Machine:** gsv
**Assets:** [decision report](../../guides/plan-global-map-efficiency-experiments.md); [evidence snapshot](2026-09-08_global-map-research-evidence.json); [CPU gradient fixture](2026-09-08_endpoint-gradient-diagnostic.py); runtime receipts under `gsv:/data/latent-basemap/sandbox/`.

The owner asked for a broad evaluation of the research program, additional literature, and creative experiments that could justify GPU spending over the next several days. This review proposes work; it does not allocate or launch that GPU budget.

## Scope and evidence

- Indexed 318 saved summary files across 84 dataset families. This inventory is not a forensic reproduction of every experiment. Read the major basemap/encoder/update/demo threads, relevant guides and literature notes, and the SAE trust ledger; audited selected decisive receipts and current training code.
- Captured 21 JSON receipts and hashes of four runtime source files. The evidence snapshot preserves original receipt claims for traceability; the report supplies qualifications and corrections.
- Added eight primary-literature summaries, 0233–0240: auxiliary-coordinate parametric embedding, GradCache, LocalMAP, h-NNE, UMATO, tree projection mappings, GNN-DR, and dimension regularization for SGNS. Kept historical duplicate literature identifiers intact. Added dated corrections to the runtime interpretation in note 0199 and the transferred false-negative guarantee in note 0201.
- No new GPU workload, remote message, or queue mutation. The previously authorized projection service completed, and the separate 12M DINO PCA run was actively training with no final summary at inspection.

## New CPU checks

**Saved graph agreement:** memory-mapped `gsv:/data/latent-basemap/sandbox/monet-random-dino-6m/knn_indices.npy` and `gsv:/data/latent-basemap/sandbox/monet-random-dino-6m-pca768/knn_indices.npy`, both shaped 6M × 15. Selected 20,000 rows using NumPy's default RNG with seed 20260907, without replacement, sorted for locality. Removed self if present (none were found). Mean set intersection divided by 15 was **0.8928266667**, with p05/p50/p95 **0.7333/0.9333/1.0**. Approximate graph-construction differences can contribute. This is descriptive agreement, not an exact truth audit or a map-quality score.

**Gradient identity:** the linked CPU fixture uses 512 rows, 4,096 fixed pairs, a deterministic pointwise MLP and a radius-weighted negative loss. Direct, unique-endpoint, and cached-coordinate-gradient paths produced identical losses; maximum absolute parameter-gradient differences were **6.94e-18 / 7.81e-18** in float64. The fixture deliberately does not validate CUDA/AMP behavior, sampler changes, throughput or training convergence. It ran with CUDA visibility disabled and two CPU threads.

**Cost accounting:** 6M full training took 19,165.14 seconds; PCA768 took 17,727.24 seconds, a **7.50%** saving. Both saved input substrates are 18.432 GB because full uses fp16 and PCA uses fp32. Full run pair counts imply 33,784,791,040 endpoint instances in the current forward pattern, not a measured FLOP count.

## Proposed spending and decision

The report defines a common original-space held-out evaluator and a **12-hour initial GPU cap** across four experiments: alternating coordinate/head training (4 h), original-graph input compression (3 h), endpoint reuse/grouped negatives (2 h), and local residual repair (3 h). These are total arm budgets including scoring, not forecasts. Up to 24 additional hours are conditional on measured quality/time gates. Failed arms release their budgets; second datasets or update sequences take priority over routine seed replication.

Highest-upside idea: adapt Method of Auxiliary Coordinates to our actual training recipe. Unlike fixed-teacher distillation, targets and the mapping co-adapt. It must be judged on the deployable head, with all teacher/refresh costs included. Highest-confidence diagnostic: keep full-D graph/truth fixed while reducing network input dimension. Neither result is established yet.

## Projection completion verified during the review

The already-authorized `gsv:dino-6m-fullcorpus.service` reports Result=success and ExecMainStatus=0. Its persistent active state is from the completed service configuration, not an ongoing GPU projection. Status records **633.775 seconds joint wall** for both 103,816,750-row projections and **333,447,168 bytes (318 MiB) peak CUDA allocator reservation**. This excludes non-allocator CUDA overhead.

The service journal confirms seven maps rebuilt with density-count conservation and browser checks passing for map pairs, deep links, zoom/pan, mobile and HTTP/browser errors. See [both full-corpus 6M heads](http://gsv.local:8800/basemap-maps/latest-images/?left=dino-6m-104m&right=dino-6m-pca768-104m). The [original queue record](2026-09-07_dino-fullcorpus-projection-queue.md) remains the launch history.

## Verification and limitations

Checked new local Markdown links, JSON parseability, receipt arithmetic, literature-number collisions and diff whitespace. No application tests are needed for this knowledge-base change. Results are not directly comparable across metric generations, encoder truths, retrieval budgets, or member/held-out protocols unless the report explicitly establishes a shared contract. No new training result, speedup, semantic guarantee or novel algorithm is claimed.
