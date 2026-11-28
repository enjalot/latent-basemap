# October 2026 embedding-lens results

The useful research outcome is a **reusable lens with separate display, retrieval and grouping outputs**. Native 3D remains the interaction target, with 2D available for flat views. Richer coordinates can retain relationships that those displays cannot express. Clusters add a different reduction: grouping examples into units that can be inspected and named.

This campaign studies a fixed MONET 1536D stored-embedding contract. A lens is tied to that encoder contract, its fitted support, preprocessing and projection version. Held-out examples from the measured source populations test transfer within that scope. The results do not establish a universal semantic manifold or reliable transfer to arbitrary new source distributions.

## What changed the design

| Question | Accepted finding | Consequence |
| --- | --- | --- |
| Should interaction move to 4D or 12D? | Those widths were exploratory probes. Native 2D/3D heads and a reusable composite interface are qualified. A later fresh native3 reciprocal-confidence test leaves its primary gain unresolved. | Keep 3D interaction and a required 2D view. Neither a spectrum nor a chosen output width identifies intrinsic dimension. |
| Does more room help retrieval? | On the third fresh 8×288-query panel against 103,814,446 eligible references, the fixed residual correction improves PCA96 B250 by 2.344 percentage points and PCA192 by 0.694 points. | Rich retrieval coordinates have measurable value on this panel. They need not be camera coordinates. |
| Do retrieval improvements carry into grouping? | On an exposed matched panel, PCA192, affine192 and MLP192 clustering contrasts remain unresolved. A separate fresh 512-query confirmation raises PCA384 agreement over PCA192 by +0.012360 [0.002290, 0.022264], with slightly lower coverage and mixed resample stability. | Evaluate agreement, coverage and stability independently before selecting a grouping representation. |
| Is the learned correction necessarily complex? | A single affine correction beats the fixed MLP in the historical 2,048-query/1M-reference screen. Its public CPU implementation matches the historical GPU B250 contributions. | Keep simple corrections as controls. Fresh affine quality remains unmeasured. The radial bound and normalization make the complete mapping nonlinear. |
| Has the complete search frontier been measured? | Historical equal-byte HNSW and separate full-source PQ results are available. The later matched full-corpus three-index comparison closed incomplete. | Exhaustive quality, coordinate bytes and projector timing cannot establish end-to-end search superiority. |

The [Moonshine research article](http://gsv.local:5194/explorations-embedding-lens) retains the larger sequence of subset, UMAP, width, support-omission and objective experiments. Its interactive panels keep distinct query populations separate. Subset-trained models can project new stored embeddings without rebuilding their training graph; the remaining question is which relationships survive on the incoming population.

## Fresh retrieval result and its scope

B250 measures recovery of the source-space top 15 neighbors within 250 exact mapped candidates, with complete boundary-tie credit. This experiment used 288 new queries from each of eight sources, FP32 queries and FP16 reference coordinates decoded without renormalization. It evaluated all 103,814,446 eligible references.

| Prespecified contrast | Difference in source-macro B250 | Family-adjusted interval |
| --- | ---: | ---: |
| Residual96 − PCA96 | +2.344 percentage points | [2.112, 2.572] |
| Residual192 − PCA192 | +0.694 percentage points | [0.567, 0.833] |

The two contrasts share 10,000 paired within-source draws. Intervals condition on the fixed models, support and reference population. This is the third fresh retrieval panel; its percentages must not be pooled with the historical 1M screen or other fresh panels. The precise GPU endpoints and projection contexts are recorded in the [result](evidence/precision-frontier-fresh/result.json) and [protocol](evidence/precision-frontier-fresh/protocol.json). The [saved audit](evidence/precision-frontier-fresh/audit.json) and [root acceptance](evidence/precision-frontier-fresh/root-acceptance.json) define which claims were independently replayed. This experiment does not qualify every optional CPU export or establish ANN latency.

## Interfaces integrated in the repository

| Interface | Output and intended use | Qualification and evidence |
| --- | --- | --- |
| [CompositeLens](COMPOSITE_LENS.md) | 2D/3D display, learned96 grouping coordinates and PCA192 retrieval | Fixed stored-embedding contract; projection and assignment replay with versioned identities. |
| [Reference codec](REFERENCE_CODEC.md) | PCA192 FP16 reference codes | 384 coordinate bytes per row; IDs, model, graph and temporary memory are additional. |
| [Bounded residual projector](RESIDUAL_PROJECTOR.md) | Optional fixed residual96/192 retrieval coordinates and codes | Exact CPU implementation replay and separate historical per-query metric parity. |
| [Bounded affine projector](AFFINE_PROJECTOR.md) | Optional fixed affine192 retrieval coordinates and codes | Exact CPU replay, historical metric parity and measured complete projection-call timing. |

These are opt-in research interfaces with separately supplied model assets. The actual bundle, weights, coordinate identity, precision and batch context are part of each result. No raw-image encoder, default promotion or new public PCA384 projector is implied. The qualified grouping partition in CompositeLens remains unchanged.

At batch 64, complete affine192 CPU projection medians were 1.295/1.294 ms in two workers, versus 1.537/1.539 ms for the fixed MLP192. Those descriptive timings exclude the encoder, source fetch, ANN and network. A model with fewer stored coordinate bytes can still have a slower or larger complete search system.

## Clustering, display and incomplete studies

- [Matched retrieval/clustering](RETRIEVAL_CLUSTERING.md): neither correction contrast establishes better grouping than its matched control.
- [PCA384 clustering](PCA384_CLUSTERING.md): separate development and fresh 512-query panels resolve higher agreement. Fresh coverage falls slightly and stability is mixed; the accepted audit required an explicit time extension after the original one-hour allocation was missed.
- [Native3 reciprocal confidence](NATIVE3_RECIPROCITY.md): the fresh primary interval includes zero; no display-weight replacement follows.
- [PCA384 retrieval](PCA384_RETRIEVAL.md): evaluator cache failure prevented scoring. Separate basis-geometry acceptance does not supply retrieval quality.
- [Matched full-corpus ANN](SAME_PANEL_ANN.md): native lifecycle verification and admission failures left the complete comparison unfinished.

Human navigation, semantic cluster usefulness, training-seed uncertainty and transfer to unseen source distributions remain open. Matryoshka-style nested coordinates motivate ordered representations, but do not guarantee that the same prefix optimizes navigation, retrieval and grouping. The practical target is a set of representations with explicit quality/cost tradeoffs, evaluated on the same population when making a Pareto comparison.
