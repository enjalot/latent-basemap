# Round 2 figures

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

These figures summarize the [question report](report.md), [full numerical results](results.md), [analytical diagnostics](diagnostics.md) and [bounded continuations](continuations.md). All numerical evidence and original plots remain unchanged. Teacher/serving v2 fixes presentation only.

## Teacher quality and transfer

![Teacher quality and transfer](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/teacher-transfer-v2.png)

[SVG](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/teacher-transfer-v2.svg)

## Coordinate fidelity and direct propagation targets

![Coordinate fidelity and direct propagation targets](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/diagnostic-fidelity-v1.png)

[SVG](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/diagnostic-fidelity-v1.svg)

## Propagation insertion and fitted feasibility

![Propagation insertion and fitted feasibility](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/propagation-mechanisms-v1.png)

[SVG](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/propagation-mechanisms-v1.svg)

## Zero-move identity decomposition

![Zero-move identity decomposition](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/propagation-id-atom-v1.png)

[SVG](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/propagation-id-atom-v1.svg)

## Hard-anchored arrivals

![Hard-anchored arrivals](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/anchored-growth-v1.png)

[SVG](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/anchored-growth-v1.svg)

## Warmed growth memory and time

![Warmed growth memory and time](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/growth-balanced-cost-v1.png)

[SVG](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/growth-balanced-cost-v1.svg)

## Serving quality and latency

![Serving quality and latency](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/serving-tradeoffs-v2.png)

[SVG](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/serving-tradeoffs-v2.svg)

| Dataset / width | Exhaustive FP32 MB | Exhaustive SQ8 MB | IVF SQ8 MB |
|---|---:|---:|---:|
|OpenAlex / 32|190.7|94.7|102.8|
|OpenAlex / 96|446.7|158.7|167.1|
|FineWeb / 32|194.7|98.7|106.8|
|FineWeb / 96|450.7|162.7|171.1|
|MONET / full DINO / 32|197.3|101.3|109.4|
|MONET / full DINO / 96|453.3|165.3|173.7|

Complete bundles include the native query model, index, IDs, PCA and native display cache. Index bytes are identical for 32 and 128 probes. Warm index timing excludes embedding, query projection, network and UI. All panels condition on their fixed rosters and fit/order instance.
