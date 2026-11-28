# Wider native 3D at the full eligible populations

Prospective identity: **UC-B2-U6-capacity-full-corpus-v1**. This follows the [registered width/dimension study](capacity-dimension-plan.md), without another fit. The [living report](capacity-full-corpus.md) distinguishes pending work, cost decisions and completed evidence.

The question is whether a width gain at one or four million references survives the largest eligible population. This directly extends the original goal of placing more unseen points reliably in a persistent 2D/3D map. The independent hierarchy/window and seam studies continue.

## What changes and what stays fixed

Reuse the four A4M, seed-42, 650,874-update models in each space: width1024/2048 crossed with native2D/3D. The two 2D models and smaller3D model already have complete full-population scores. Only the wider3D full coordinates and scores are new. The models, input embeddings, source graph, training histories, point identities and coordinate rule stay fixed. More candidates can change a point's neighbors without changing its coordinates.

| Existing space | Full eligible clean references | Full eligible serving references |
|---|---:|---:|
| OpenAlex DenseOn 768 | 6,275,644 | 18,275,644 |
| MONET DINO PCA-768 | 69,722,800 | 92,722,800 |

Clean references exclude the frozen union of proposed training and query families. Serving references may include fitted records. Neither count is presented as the raw corpus size. The existing 1,024 density-development query families and CPU-FP64 source truth are reused. These are exposed exploratory outcomes; confirmation and predecessor reserves remain closed.

All new coordinates use canonical CPU-FP32 inference. A single full serving array per space supplies the clean view through the existing mapping. Before scoring, verify the complete input-vector stream hash against the smaller3D manifest, exact equality of every query and all four million overlapping clean coordinates against the wider model's completed prefix projection, identical reference mapping, and finite full coordinates. The retired smaller3D coordinate cache is unnecessary; its retained manifest and scores are sufficient.

## Hypotheses and interpretation

- **Width survives density:** wider3D retains useful recovery gains at the largest populations. A vanishing or reversed gain instead identifies a population-dependent limitation of this fitted width comparison.
- **Width and dimension interact:** the paired difference of differences may vary by inspection budget and population. Retain both main effects and their interaction; the best mean alone cannot identify the mechanism.
- **Relative improvement can coexist with poor utility:** absolute zero recovery, tails and source-distance excess may remain unacceptable even when all mean contrasts are positive. No reliable fine-detail claim follows from relative gains alone.
- **Competition differs from changing targets:** original1M source neighbors are tracked separately from each population's current source neighbors. For clean1M→4M→full, compare the same query families under both targets. Fixed-target recovery must be nonincreasing at B15/B250/B2000; fractional candidate budgets grow and have a different interpretation.

Retain all six quality budgets, absolute and paired uncertainty, zero fractions, inverse-budget tails, source excess, coverage, source cohorts, density and collisions. Reuse the existing separate broad-geometry and version-movement results; do not label their16K panel as full-corpus topology. One fitted model per cell supplies no fit/draw uncertainty. Original scientific effect and harm margins remain unchanged; promotion is not assessed.

## Cost admission and stopping

Sixteen CPU stages, **104.211 CPU-core hours maximum**, zero additional GPU-stage hours, and **1.39GiB** new retained storage. Bounds include controller overhead. The complete enrolled campaign forecast is checked against232CPU-core hours before the8-hour closeout reserve. Both wider3D archives gate this work, preserving the previously registered large-fit storage peak. The post-capacity peak with H10 and both new arrays is approximately5.679GiB, including the existing closeout reserve; the earlier fit peak remains below6GiB. Physical free-space floors remain mandatory.

Projection bounds are3,000 seconds for OpenAlex and21,600 for MONET. Before projecting, forecast:

`2 × max(new 4M total time × full/4M, old full source-read time + new 4M inference time × full/4M) + 600 seconds`.

Full clean/serving score bounds are2,400/5,000 seconds for OpenAlex and11,000/11,000 for MONET. Each gets an independent timing gate:

`4 × matched smaller3D full-score elapsed × max(1, new 1M calibration rank time / old 1M calibration rank time)`.

No quality outcome enters these decisions. Failure of one population gate does not suppress the other. No automatic retry, roster reduction, parameter sweep or bound increase is authorized. A failed gate remains unresolved. New fits are unnecessary; the remaining wide fit/archive plus conservatively serial MONET projection and scores have a14.53-hour bounded path before the numerical cutoff at4:13a.m. Eastern on October31. Independent OpenAlex and H10 work use the remaining CPU/GPU slots subject to aggregate resource limits.

The pipeline and job receipts are durable. Full projection emits progress and keeps partial state, but an interrupted projection is not assumed automatically resumable: any continuation needs a new reviewed execution identity and cost admission. Stop admitting numerical work early enough for the fixed5:13a.m. Eastern check-in. Failed attempts, construction, validation and scoring remain charged. Budget exhaustion is not a rejection of width, native3D or universality.
