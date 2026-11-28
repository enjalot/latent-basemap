# Analytical diagnostics — target fidelity and fitting constraints

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-design-space-20261027/round2`

These diagnostics add no training. They use existing targets, predictions and query rosters. All query uncertainty is conditional on this fixed experiment; training-row bootstrap does not certify complete identity families or unseen-row transfer.

## Overlapping teacher coordinates

The weighted mean exactly minimizes the registered coordinate MSE component; clipping to the original movement box gives its constrained minimum. Uncovered rows stay native. Students also optimize relational and anchor terms, and can move uncovered rows, so the coordinate-error gap does not uniquely identify capacity or optimization. These coordinate tables are fitted-row oracles, not unseen-row projectors.

| Dataset | Native coordinate MSE | Uniform mean | Weighted minimum | Box-constrained minimum | Frame student | Frame + anchor student |
|---|---:|---:|---:|---:|---:|---:|
|OpenAlex|1.17663|5.97629|0.48212|0.59345|0.60088|0.60080|
|FineWeb|1.20999|0.58508|0.46628|0.60221|0.61027|0.61003|
|MONET / full DINO|1.16501|2.10706|0.42979|0.53786|0.54355|0.54347|

| Dataset / fitted coordinate table | B15 | B250 | B2000 |
|---|---:|---:|---:|
|OpenAlex / weighted_mean|0.0292|0.1453|0.4396|
|OpenAlex / weighted_mean_bounded|0.0326|0.1513|0.4607|
|FineWeb / weighted_mean|0.0435|0.1867|0.4698|
|FineWeb / weighted_mean_bounded|0.0521|0.2031|0.5016|
|MONET / full DINO / weighted_mean|0.1477|0.3922|0.6141|
|MONET / full DINO / weighted_mean_bounded|0.1589|0.4013|0.6260|

## Movement-box lower bound for propagation

At each fitted bias, independent pairs are allowed any distance reachable inside the per-coordinate movement box. This optimistic bound ignores global geometric consistency. A high lower bound can explain failure at that bias; a low lower bound does not establish feasibility. The bias is held fixed and is not optimized by this diagnostic.

| Dataset / time | Optimistic KL / constant | Actual fitted KL / constant | Target fraction outside reachable probabilities | Residual components near the box boundary |
|---|---:|---:|---:|---:|
|OpenAlex / 16|0.099|1.279|0.209|0.026|
|OpenAlex / 1|0.275|1.537|0.174|0.039|
|FineWeb / 16|0.118|1.205|0.233|0.017|
|FineWeb / 1|0.270|1.454|0.188|0.025|
|MONET / full DINO / 16|0.051|0.712|0.217|0.005|
|MONET / full DINO / 1|0.253|1.386|0.144|0.013|

| Dataset | Native teacher-control expected positive fraction | Native propagation-control pair positive fraction |
|---|---:|---:|
|OpenAlex|0.0215|0.5001|
|FineWeb|0.0252|0.5001|
|MONET / full DINO|0.0345|0.5001|

The native training control uses a newly specified objective and sampling distribution. It is not equivalent to continuing incumbent training. Its degradation cannot make an alternative an incumbent improvement.

## Direct propagation-target retrieval

These are exact rankings of the original target probabilities over 65,536 references, with source and target-score ties retained. They distinguish source-neighbor fidelity from a student’s fit to the target. A denoising student could improve retrieval over this target, so the table is not a mathematical retrieval upper bound. Raw/calibration rounding effects are retained separately.

| Dataset / direct target | B15 | B250 | B2000 | Zero B15 fraction |
|---|---:|---:|---:|---:|
|OpenAlex / native2|0.1578|0.5563|0.7268|0.191|
|OpenAlex / cal_t1|0.0013|0.0047|0.0784|0.980|
|OpenAlex / cal_t16|0.2281|0.3263|0.4091|0.109|
|OpenAlex / raw_t1|0.0013|0.0047|0.0784|0.980|
|OpenAlex / raw_t16|0.2281|0.3263|0.4091|0.109|
|FineWeb / native2|0.2195|0.6328|0.7852|0.145|
|FineWeb / cal_t1|0.0005|0.0073|0.0760|0.992|
|FineWeb / cal_t16|0.2740|0.3594|0.4396|0.117|
|FineWeb / raw_t1|0.0005|0.0073|0.0760|0.992|
|FineWeb / raw_t16|0.2740|0.3594|0.4396|0.117|
|MONET / full DINO / native2|0.3591|0.8143|0.8750|0.055|
|MONET / full DINO / cal_t1|0.0018|0.0104|0.0854|0.973|
|MONET / full DINO / cal_t16|0.3596|0.5135|0.5901|0.031|
|MONET / full DINO / raw_t1|0.0018|0.0104|0.0854|0.973|
|MONET / full DINO / raw_t16|0.3596|0.5135|0.5901|0.031|

All six budgets, paired intervals, inverse tails, source excess, density strata, signature collisions and target-score boundary ties are in the full reports. Direct target distance is an affinity dissimilarity; it is not a Euclidean display radius.

## Source reports

- OpenAlex: [coordinate oracle](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/teacher-coordinate-oracle-openalex-denseon.json), [objective bounds](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/objective-audit-openalex-denseon.json), [direct target profiles](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/propagation-target-profile-openalex-denseon.json)
- FineWeb: [coordinate oracle](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/teacher-coordinate-oracle-jina-fineweb-en.json), [objective bounds](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/objective-audit-jina-fineweb-en.json), [direct target profiles](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/propagation-target-profile-jina-fineweb-en.json)
- MONET / full DINO: [coordinate oracle](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/teacher-coordinate-oracle-monet-dino-full.json), [objective bounds](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/objective-audit-monet-dino-full.json), [direct target profiles](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/propagation-target-profile-monet-dino-full.json)

![Target fidelity and coordinate floors](/data2/latent-basemap-research/basemap-design-space-20261027/round2/figures/diagnostic-fidelity-v1.png)
