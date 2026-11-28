# Literature reassessment after the image and language replay experiments

**Machine:** GSV
**Assets:** [ranked experiment plan](../../guides/plan-parametric-umap-sharpening-20260911.md); [catalog inventory](2026-09-11_literature-inventory.json); [posthoc tail diagnostic](2026-09-11_replay-tail-diagnostic.json).
**Status:** Review and proposals only; no GPU training launched or new GPU allocation inferred.

## Main decision

Propose an 8-hour staged first tranche: 2h learning-rate finishing comparison, 3h local derivative preservation, 3h adaptive-neighborhood graph comparison. Score existing snapshots and a two-head coordinate-blend baseline first. All costs are caps awaiting resource/throughput admission, not evidence of measured speed for the new methods.

Derivative matching is the highest-upside new stability hypothesis. Adaptive neighborhoods are the main fresh-map quality hypothesis. The practical question is whether either improves neighborhood retrieval per unit training time while satisfying old-content and arriving-content guards. More scale, repeated fixed uniform replay and generic hard-negative sweeps have weaker immediate justification.

## Review coverage

The inventory lists all **241 pre-existing files** with their original Git hashes and titles. It is a catalog screen, not a claim of full primary-paper verification. The following thematic reviews drove the decisions:

| Thread | Existing notes revisited | Evidence used to narrow the recommendations |
| --- | --- | --- |
| Core DR and global/local structure | 0001, 0003, 0005, 0011, 0023, 0026–0029, 0034–0037 | Shape, density, neighbor fidelity and semantic accuracy are distinct. No unconditional UMAP-versus-t-SNE global superiority claim is needed. |
| Contrastive losses, force shapes and parametric detail | 0137, 0198–0201, 0209–0210, 0219–0221, 0240 | Verified primary papers; corrected the reversed spectrum, neural-update theorem transfer, and exact-NEG wording. Prior narrow-negative and default ParamRepulsor failures limit blind repulsion sweeps. |
| Projection and reliability | 0172, 0179, 0204–0208, 0211–0218, 0222–0224 | Frozen inference differs from stable updates. NUMAP already failed the tested batch/reload contract. Preserve common-reference quality and unseen-point movement as separate instruments. |
| Efficient training and hierarchy | 0233–0239 and September 8 investment/follow-up/tranche reviews | Corrected alternating pilot negative; residual pilots unhelpful; endpoint reuse and PCA768 remain useful. LocalMAP-inspired collision repair was already reserved, so label it as a follow-up. |
| Curation and coverage | 0225–0229; September 6 claims review; language-mixture records | SSCD/weighted draws and inverse-density ideas do not justify automatic superiority over random sampling. Mixture gains can redistribute quality between cohorts. |
| Adjacent representation/geometric ideas | 0161, 0163–0165, 0167, 0174–0175; encoder notes catalog | These do not establish the cause of DINO/Jina drift, a semantic ceiling, or a need for a new encoder pass. No training recommendation depends on the broad memory-geometry claims. |
| Program-level prior art | August 18 prior-art sweep; September 8 investment review; September 10 arrival/replay reports | Retained practical amortization and reusable-frame motivation; did not renew unverified novelty or largest-map claims. |

Historical decisions checked in `gsv:/home/enjalot/code/latent-labs/logs/topics/basemap.md` include R0030's fuzzy-sampling rejection and R0206's terminal GrEASE/NUMAP deployment failure. A current plan must not present either as an untouched easy win. Logs supersede older guides.

New searches included 2025–2026 parametric DR, adaptive graph methods, derivative distillation, continual-learning replay and relational/tail objectives. Primary sources consulted for the selected additions are [Sobolev training](https://arxiv.org/abs/1706.04859), [MIR](https://arxiv.org/abs/1908.04742), [adaptive nonparametric DR](https://pmc.ncbi.nlm.nih.gov/articles/PMC12992600/), [CVaR](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf), and [relational distillation](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html). These become notes 0241–0245. The adaptive-graph paper is new to our collection and published in February 2026; the older learning papers supply missing mechanisms rather than newly published algorithms.

The recent GNN-DR paper was revisited but remains a different graph-dependent inference contract, with small benchmark training and multi-step inference. It is not a drop-in replacement for streaming the corpus through a compact pointwise head. The search did not identify a verified new method that makes our tradeoffs disappear; this is not an exhaustive absence/novelty claim.

## New CPU evidence

Read only confirmation arrays from:

- `gsv:/data/latent-basemap/sandbox/overseer-codex/card006-movement-arrays.npz`
- `gsv:/data/latent-basemap/sandbox/overseer-codex/card007-movement-arrays.npz`

For each arm, square its already-normalized, rigidly aligned displacements, sort them, and divide the sum of the largest ceil(.01N) values by the total. DINO IN/OUT: **.907118/.896776**; Jina IN/OUT: **.791435/.753719**. Top-5% shares: DINO **.997377/.996151**, Jina **.982757/.974452**. Source hashes, radii, support and p99 are in the diagnostic JSON.

This is an exploratory analysis of already-inspected confirmation data. It is not the native coordinate training loss, evidence that these rows were sampled during training, or proof of a density/OOD mechanism. It shows why MSE cannot casually be called tail-insensitive. The proposed derivative and refreshed-memory interventions address information/generalization, rather than assuming that merely changing the mean reduction solves the problem.

The [reproduction script](2026-09-11_replay-tail-diagnostic.py) ran with `gsv:/home/enjalot/code/latent-basemap/.venv/bin/python`; system Python lacked NumPy. No dependencies were installed. No models were trained or GPU projections run.

## Corrections and durable outputs

- Rewrote note 0198's reversed attraction–repulsion description against the [JMLR primary source](https://jmlr.org/papers/v23/21-0055.html).
- Corrected note 0220's assertion that the coordinate-pair condition applies verbatim to a shared neural network with Adam, checking the [paper's update equations](https://arxiv.org/html/2503.09101v1).
- Qualified note 0209's exact-NEG transfer and added local tested-implementation history to note 0172.
- Added five literature notes, updated the index from a stale 195 to **246 summary files**, and replaced the stale September 8 investment pointer in the research guide.
- Kept historical topic/process entries intact; new recommendations do not relax old gates or invalidate completed negative experiments.

The detailed plan specifies controls, candidate-selection versus deployment thresholds, untouched confirmation requirements, expected costs and stop conditions. Derivative preservation needs an actual higher-order-gradient/memory canary before GPU admission. Adaptive graph construction needs duplicate/tie and source-exposure audits. Those prerequisites are proposed work, not checks completed by this documentation review.
