# Second literature pass after cards008–010

**Machine:** GSV
**Assets:** [three-experiment proposal](../../guides/plan-parametric-umap-next-three-20260911.md); [CPU diagnostic](2026-09-11_next-pilots-diagnostic.json); [reproduction script](2026-09-11_next-pilots-diagnostic.py).
**Status:** Research and CPU diagnostics only. No training or additional GPU authority. Completed tranche remains closed.

## Decision

Recommend verified collision negatives (2h cap), refreshed error-directed replay (2.5h), and local-scale kernel correction (1.5h). First two are promoted from previously reserved ideas; third is newly sourced. Estimated total3.5–5.5GPUh, hard proposed cap6h inclusive of GPU preprocessing, unsuccessful attempts and scoring. These are estimates, not accepted execution cards or promised wall times. Prior unused hours are not automatically reallocated.

The ranking follows the owner's interest in a practical pipeline: two independent fresh-map quality/fidelity mechanisms and one focused update-stability experiment. No new encoder pass, seed-only replication or larger rung is recommended yet.

## What was reviewed

Revisited the [first September11 literature review](2026-09-11_parametric-umap-literature-review.md), its241-file pre-review [inventory](2026-09-11_literature-inventory.json), the current246-file catalog, September8 investment/corrected-pilot records, September10 arrival/replay reports, and the completed September11 sharpening record. Re-read relevant mechanism notes: ParamRepulsor0201, OOS0204, evaluation0216–0218, contrastive/negative sampling0198–0210, efficient/hierarchical methods0233–0240, and preservation/replay0241–0245. This is a targeted reassessment plus a new catalog screen, not an independent verification of every library statement or underlying paper.

Directly checked live kernel/negative weighting in `gsv:/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/core.py`, card010 fixed15 admission/input contracts, corrected card009 scoring provenance, and original snapshot per-query arrays. In particular, the current fog term weights a mid-distance band and the negative loss has a smooth cap; a proposed hard-negative sampler must account for both.

Primary-source checks:

| Source | Use and limit |
| --- | --- |
| [LocalMAP](https://arxiv.org/html/2412.15426v1), algorithm section | Supports local pair resampling. Our plan keeps positive edges unchanged and adds encoder verification; it is a custom intervention. |
| [ParamRepulsor](https://arxiv.org/html/2411.15894v1), method/AppendixE | Its false-negative calculation defines positives by fixed-k membership. It does not guarantee semantic safety of negatives in our distribution. Cleaned contradictory program claims left under the earlier correction in note0201. |
| [MIR](https://papers.neurips.cc/paper_files/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html), primary conference source, and existing method note | Supports selective memory retrieval. Current-error refresh is retrospective, distinct from virtual-update selection. |
| [ScaleMAP](https://arxiv.org/html/2605.30597v1), method/results/limitations | New library note0246. Local-scale adaptation is a hypothesis for our sampled neural objective, not a demonstrated transfer. |
| [DiRe–RAPIDS](https://arxiv.org/html/2604.25209v1), method/evaluation | New note0247; retained as a comparator rather than another neural training experiment. |
| [JORC-UMAP](https://arxiv.org/abs/2601.16552), abstract only | Curvature and neighbor-overlap priors are adjacent graph ideas. Full algorithm/code was not verified, so not used to prescribe a run. |
| [Trust Region Continual Learning](https://arxiv.org/html/2602.02417v1), method/results | Fisher regularization plus replay is evaluated in diffusion/control. A parameter trust region does not directly enforce our unseen-coordinate bound. Lower priority than first testing observed-error coverage. |

Searches also surfaced already-collected out-of-sample UMAP and GNN-DR, ParaDime, and retrieval-compression work. None supplied verified evidence that a replacement would improve our2D pointwise projection contract. Search results and abstracts are discovery aids; they are not evidence of a tested basemap improvement or an exhaustive novelty search.

## New evidence, reproducible without GPU work

Script runs with `gsv:/home/enjalot/code/latent-basemap/.venv/bin/python`, two BLAS/OpenMP threads and cKDTree workers2. It loads existing arrays, uses bounded1024-pair feature blocks and stores source hashes and query IDs. No dependencies installed; no model trained/projected on GPU; no replay/mining pool written for training.

An [independent calculation audit](2026-09-11_next-pilots-diagnostic-audit.json) checks scalar neighbor membership/distances on64 queries, the loss-cap derivative by finite differences, tail-set intersections, unique confirmation IDs, source/script identities and new document links. It passes; these checks do not establish ANN completeness or semantic labels.

**Collision diagnostic:** seed11013,400 train queries per source across five sources,15 nearest map neighbors each against the300K training draw. Self is excluded robustly even under coordinate ties. Of30,000 pairs,55.38% are outside both ANN encoder-k60 lists, but only3.6533% also exceed1.25 times the larger endpoint d60. The stricter1,096-pair population exists across all five sources (2.57–5.05% per source). Exact pair distances use renormalized stored-fp16 embeddings; neighbor membership/radii use the existing ANN graph. This is exploratory training evidence, not a held-out result, semantic error rate or proof about the full corpus.

Full-draw p90 map radius is21.03194. None of the strict collisions lies in[.1,.4] times that radius; production computes the radius within each batch. This supports checking whether the mid-distance fog term misses the tightest collisions, not claiming the current optimizer never repels them. The tanh cap multiplies the raw negative-loss gradient by `sech²(BCE/4)`: median.2853/p5.1049 across these pairs. Actual neural-gradient effectiveness is unmeasured and required before admission.

**Temporal tail diagnostic:** uses native normalized movement at35K and140K from the previously saved common-ID snapshot arrays. DINO early-top5% captures91%/94% of final-top1% for IN/OUT; same-top1% overlap51%/62%. Jina captures84.5%/91.5%, overlap48.5%/51%. Exposed confirmation rows remain development-only and must never enter replay. These within-trajectory associations motivate early detection; they do not demonstrate generalization from a selected training pool or prove a causal failure mechanism.

**Local-scale diagnostic:** binary fixed15 RMS encoder radii have p5.38556/p50.80276/p951.06554; p95/p5=2.7636. This is not the paper's fuzzy-weighted radius or an intrinsic-density estimate. Source medians vary. The proposed within-source shuffled-radius control helps distinguish local information from source-level redistribution.

## Reasons not to repeat the previous bets

- **Derivative preservation:** its endpoint auxiliary error fell while quality worsened; equal gradient norm at one state did not control the full trajectory. Another coefficient sweep lacks a strong diagnosis and is not included.
- **More fixed/stronger uniform replay:** card009's stronger-pointwise control did not solve the tail. We now test which examples are encountered, at fixed weight and matched refresh cost.
- **Another k sweep:** card010's original viability gate failed, and the exploratory trained method also lost recall. The new scale experiment keeps neighbor membership and positive weights fixed.
- **Fast nonparametric teacher replacement:** prior alternating/distillation failures make graph-layout speed alone insufficient. Score the projected head, not just the teacher coordinates.
- **Coordinate clipping:** would mechanically cap movement but can change neighborhoods and add inference complexity. No evidence yet that clipping retains the arriving-quality gain; the measured uniform-blend baseline already illustrates this tradeoff. It is not one of the recommended training pilots.
- **Topology-only or visual promotion:** a different diagnostic can expose a useful tradeoff but cannot turn an old failed preregistered test into a pass.

## Durable changes

Added notes0246–0247, refreshed the index count to248, removed contradictory program-level claims from note0201 while retaining its prior correction, wrote the costed proposal and this review, and updated the living research-guide pointer/topic log. Historical plans/results and gates remain intact. Next step is an owner-selected allocation followed by frozen cards and production admission; no runner launch was requested.
