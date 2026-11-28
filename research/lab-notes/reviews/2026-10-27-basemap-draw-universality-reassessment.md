# What the disjoint draw experiments establish about basemap universality

**October 27, 2026.** Three disjoint 2M training samples produced similar average heldout retrieval scores in both MiniLM and CLIP. They did **not** establish that the resulting maps had nearly identical geometry, that 2M covered every important region, or that those maps retained useful neighborhood resolution against a 100M reference population. This correction motivates the [Universality and Capacity research plan](../../guides/plan-basemap-universality-capacity-20261027.md).

## The experiment we already did

The August 30–31 study trained three neural 2D heads, A/B/C, on disjoint 2M samples using the same recipe and seed 42. Initialization fingerprints match within each embedding space. MiniLM held source composition fixed at 40/25/25/10 percent Fineweb/RedPajama/Pile/Starcoder. CLIP used the existing 30,369,256-row SISAP pool and a fourth, disjoint 2M sample D for shared evaluation. MiniLM used the shared 250K a1-neutral population. Each head also projected all three training samples, allowing comparisons between fitted and unseen populations.

These are real independent-support experiments, unlike nested training prefixes or repeated sampling of references for one frozen model. Disjoint samples from one finite pool are dependent through sampling without replacement; their shared seed also does not supply independent fit replications.

| Historical readout | MiniLM mixed text | SISAP CLIP768 |
| --- | ---: | ---: |
| Shared-evaluation FFR, head A | 0.31308 | 0.66514 |
| Shared-evaluation FFR, head B | 0.31675 | 0.66359 |
| Shared-evaluation FFR, head C | 0.31649 | 0.66027 |
| Range across three draws | 0.367 percentage points | 0.486 percentage points |
| Same-support seed 42 versus 43 range | 0.804 percentage points | Not measured |
| Fitted minus cross-draw FFR | 6.17–6.86 percentage points | 4.76–5.28 percentage points |

Here FFR means the historical `quick_ffr_v2` recovery of 15 source neighbors within 0.1% of the evaluation population, using up to 20,000 deterministic query rows and excluding the query itself. Thus a 250K reference population supplies about 250 map candidates, while a 2M population supplies about 2,000. These numbers are not modern B15 results and should not be compared across those populations as a fixed-cost task.

The scorer prefers a saved exact `knn_indices.npy`, but can fall back to fuzzy-edge weights. The retained score JSON does not persist which branch supplied every historical truth set. The table is a faithful reading of the stored results, not a new certification of exact source truth, boundary ties, or modern family exclusions. The [source record](2026-10-27-basemap-universality-source-record.json) preserves the score and proof records used here.

## The geometry interpretation needs correction

The original report described a mean Procrustes point deviation near 0.0012 as “tiny.” The scorer calls `scipy.spatial.procrustes`, which centers and scales the reference configuration so that its **total** squared radius is one. Its RMS point radius is consequently `1 / sqrt(number of points)`. An unnormalized mean point displacement in these units becomes small as the evaluation population grows. [SciPy Procrustes documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.procrustes.html).

The stored disparity is the sum of squared aligned residuals. A directly interpretable, population-size-independent quantity is:

```text
RMS aligned residual / reference RMS radius
    = sqrt(disparity / n) / sqrt(1 / n)
    = sqrt(disparity)
```

| Pair | Stored disparity | RMS residual as fraction of reference RMS radius |
| --- | ---: | ---: |
| MiniLM A–B | 0.50064 | 0.708 |
| MiniLM A–C | 0.78736 | 0.887 |
| MiniLM B–C | 0.46341 | 0.681 |
| MiniLM baseline seed 42–43 | 0.46968 | 0.685 |
| CLIP A–B | 0.38440 | 0.620 |
| CLIP A–C | 0.42240 | 0.650 |
| CLIP B–C | 0.40058 | 0.633 |

These are substantial residual differences after a fitted similarity alignment. Similar overall map spread does not remove them. This does not by itself show which neighborhoods changed: the old study did not report direct agreement between the heads' neighbor sets, per-query error overlap, or region-level stability. Average retrieval quality can agree while maps disagree about locations and individual successes.

The comparison of a three-draw range with a two-seed difference is descriptive. It does not estimate a reliable population variance decomposition or establish that sampling matters less than initialization generally. Equal initialization controls one source of variation; the draw also changes the graph and the data-dependent optimization trajectory.

## Identity evidence and its limits

The stored MiniLM proof reports zero pairwise source-coordinate intersections and zero evaluation overlap after an important repair. The a1 evaluation set used incompatible corpus/shard identifiers. Exact embedding-content comparison removed 19,435 otherwise hidden overlaps. The CLIP proof reports zero intersections among A/B/C/D by source row. These records establish the checks they name; they do not establish the current benchmark's complete document/duplicate-family exclusions.

The historical text's “150M pool” description is also not a reliable population definition: the retained MiniLM proof lists much larger individual source pools. Future claims must bind the actual eligible source inventory, mixture weights and exclusion rules rather than inherit that label.

## What this changes about the scale question

The defensible historical conclusion is **average IID quality was fairly insensitive to these three composition-matched 2M draws under this recipe and metric**. Fitted populations still enjoyed a substantial advantage. Stable coordinates, rare-region coverage and full-density fidelity remain separate questions.

Later evidence makes a blanket saturation claim less plausible:

- [Scale Explained](../../../latent-basemap/experiments/scale_explained_20261026/README.md) finds the neural 4M advantage unresolved at 323,102 successful updates but positive at 650,874 updates: +0.288 percentage points B15, 99% interval [0.011, 0.573]. Changing the negative-window size also changes the conclusion. This is one coarse-map recipe and seed, with 1M heldout references.
- The [September full-density study](../../logs/process/2026-09-13_autonomous-research-closeout/public-research-summary.md) found B250 around 76% at 250K references and around 8% at 103.8M for four frozen 3D heads. It recomputed source truth at each tier, so both competition and target neighbors changed. A corpus-fraction budget recovered much more by inspecting many more candidates.
- The [Design Space depth review](../campaigns/basemap-design-space/depth-review.md) distinguishes millions of pair events and 1M evaluation references from only 33,766 unique supervised records in the sharing study. Those quantities cannot stand in for training coverage.

The follow-on investigation therefore needs independent support draws, fit replication, a training-size by parameter-count comparison, optimization controls, explicit output dimension, rare/shifted cohorts and reference-density scaling. A flat mean curve on one of those axes cannot settle the others.

## Audit scope

This reassessment reads the existing builders, scorers, model definition, score files and proof JSON. It recomputes only summary arithmetic, including square roots of stored disparities. It does not retrain heads, regenerate projections, recompute source neighbors, or rerun full disjointness proofs. Historical results remain intact; this is a correction to their interpretation.

Runtime sources: [original study](../../../latent-basemap/experiments/sandbox/DRAW_UNIVERSALITY.md), [text scorer](../../../latent-basemap/experiments/sandbox/p_drawuniv_score.py), [image scorer](../../../latent-basemap/experiments/sandbox/p_imguniv_score.py), and [FFR implementation](../../../latent-basemap/experiments/sandbox/knobs_2m.py). Artifact paths and hashes are in the source record.
