# Frozen-code display capacity: better regression is not yet useful geometry

A larger decoder reduces native-coordinate error by **14.0% [11.4%,16.6%]** on exposed development queries, meeting the prespecified10% mechanism margin. Its B15 gain is **0.078 pp [0.016,0.145]**, excluding the useful0.5 pp margin. Coordinate approximation and neighbor recovery remain different outcomes.

[Registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/frozen-code-readout-screen-v1.json) · [Report and complete profiles](/data2/latent-basemap-research/basemap-design-space-20261027/reports/frozen-code-readout-screen-v1.json) · [Exact restart/reorder qualification](/data2/latent-basemap-research/basemap-design-space-20261027/reports/frozen-code-readout-qualification-v1.json).

## What did we hold fixed?

The learned independent96D encoder is frozen. Fresh128-wide and512×512 decoders share2M native-coordinate training targets, the same32,768×1,024 uniform row draws, zero output initialization, optimizer/schedule and original training-only display scaling. This isolates decoder capacity within the tested recipe. A512×512PCA96 decoder has identical readout capacity; a1536D source-input control has extra input-layer parameters and is a descriptive feasibility control.

The primary unseen evaluation uses all4,096 exposed MONET development queries against1M heldout references, with original1536D truth and complete eligibility. Fitted error is measured on every2M training row. Its mean is an exact finite-population measurement, not an independent sample or fitted-retrieval score. No encoder, teacher or source graph is refit; no confirmation is admitted.

## Fitted and unseen behavior

Final results:

| Input/readout | Parameters | Full training MSE | Dev MSE | B15 | B250 | B2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned96,128-wide |12,674|25.287|24.473|0.195%|2.736%|16.403%|
| Learned96,512×512 |313,346|21.871|21.048|0.273%|3.857%|20.952%|
| PCA96,512×512 |313,346|37.057|36.441|0.212%|3.101%|17.095%|
| Source1536,512×512 |1,050,626|15.983|15.877|0.259%|4.209%|23.135%|
| Native2 control |Inherited native model|Exact target|Exact target|10.117%|62.007%|85.601%|

The native row describes the target map itself, not another readout fit. The larger learned-code head improves full training MSE by13.51% and development MSE by13.99%. Their similar errors locate a substantial approximation failure already on fitted identities; unseen-query generalization alone does not explain it. This does not identify optimization, architecture or objective weighting as the sole cause.

The larger readout supports broader-budget gains over the narrow head: B250+1.121 pp [0.884,1.364] andB2000+4.549 pp [4.028,5.062]. These remain far below the native map. The larger learned decoder has96.36% zero B15 recovery, versus97.46% for the narrow head and40.60% for native2. All three primary tests use98.3333% family intervals; secondary profiles retain their labels.

The raw-source control lowers regression error further without recovering useful tight geometry. Since its input retains the original source vectors, compressed-code information loss cannot explain every readout failure. Its extra parameters and the fixed training schedule prevent a clean information-only comparison. The evidence does not prove a code lacks the information needed by a different decoder.

## Cost and execution limits

The capacity contrast raises decoder parameters from12,674 to313,346, roughly24.7×, while leaving the encoder fixed. PCA and learned wide heads have equal readout capacity; the source control is1,050,626 parameters. Feature, model, saved-coordinate and stage bytes are separately recorded. Source lookup/projection is part of cost.

The source-control stage finished all32,768 updates and both query/training maps but timed out during its second1M-reference projection. A separately registered continuation verified saved models and257 query projection witnesses, then computed only the missing reference map. The original301.4GPU-second failed stage remains charged, as does the continuation. Optimization-only timing was not persisted before timeout and is reported unavailable, rather than reconstructed as a measurement. [Continuation](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/frozen-readout-source-projection-v2.json).

## What deserves investment next?

The unchanged decoder recipes stop within tested scope. A larger parameter sweep is not justified by these results alone. A future capacity/optimization investigation should first show that its fitted approximation can recover native neighborhoods, then test unseen projection with the code held fixed.

A practical alternative is to keep retrieval and display separate:96D int8 retrieval plus nativeFP32 two-coordinate display requires104 coordinate bytes per reference, versus96 for retrieval alone. At1M references the native display adds8MB, before IDs, models and index costs. This arithmetic does not measure serving/ANN latency, but it avoids requiring the unsuccessful decoder to regenerate known native coordinates. The existing source-matched artifacts already support both representations.

Validity is supported by fixed roles/features/targets, exact restart and full-reference rank witnesses. Capacity has a demonstrated regression and broad-budget mechanism effect. Useful tight display gains are excluded in this recipe. Promotion, new corpora and independent confirmation remain unassessed.
