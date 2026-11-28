# Why did the small chart projectors lose local detail?

[Frozen diagnostic](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-projector-diagnostic-v2.json) · [Original quality and costs](chart-projector.md) · [Window synthesis](window-synthesis.md)

H21D examines the existing fits and coordinate snapshots. It measures training approximation error, the exposed-query error gap, neighborhood retention and errors relative to local 15-neighbor spacing. No network, source target or map coordinate is changed. The original execution stopped at a count-versus-fraction identity check before writing diagnostics. Execution v2 divides eligible source weight by k=15 for the coverage check; weighted error formulas and scientific roles are unchanged, and both failed attempts remain charged. This is a bounded diagnosis, not a new search for a favorable quality gate.

## OpenAlex

| Dimension | Training MSE, query-window weighted | Query MSE | Gap, 95% CI | Teacher top15 retained | Median query error / teacher15 radius |
|---|---|---|---|---|---|
| 2D | 0.0945 | 0.1755 | 0.0810 [0.0580, 0.1053] | 0.53% | 24.54 |
| 3D | 0.0627 | 0.1180 | 0.0553 [0.0404, 0.0729] | 1.29% | 9.60 |

[All per-query artifacts, fixed error bands, window cohorts, conditional intervals and curves](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-projector-diagnostic-v2/diagnostic.json). Normalized MSE uses the teacher training-target axis scales. Training error is reweighted to the query window distribution; this reduces a window-mixture confound but does not establish a causal generalization mechanism.

2D normalized target-distance distortion: median 16.666, 90th percentile 55.925, 99th 458.995, on 1006 valid queries; 18 zero-radius/zero-coverage queries excluded explicitly.

3D normalized target-distance distortion: median 5.323, 90th percentile 17.904, 99th 91.179, on 1006 valid queries; 18 zero-radius/zero-coverage queries excluded explicitly.

The target-distance diagnostic divides distances by each map’s own 15-neighbor radius, so a common translation, rotation or scale change alone cannot explain it. Coordinate error by itself is not sufficient evidence of ranking loss; retained-neighbor and actual source-recovery readouts provide separate observations.

## MONET

| Dimension | Training MSE, query-window weighted | Query MSE | Gap, 95% CI | Teacher top15 retained | Median query error / teacher15 radius |
|---|---|---|---|---|---|
| 2D | 0.1013 | 0.1786 | 0.0773 [0.0572, 0.1003] | 0.95% | 76.05 |
| 3D | 0.0718 | 0.1199 | 0.0481 [0.0353, 0.0620] | 2.86% | 47.87 |

[All per-query artifacts, fixed error bands, window cohorts, conditional intervals and curves](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-projector-diagnostic-v2/diagnostic.json). Normalized MSE uses the teacher training-target axis scales. Training error is reweighted to the query window distribution; this reduces a window-mixture confound but does not establish a causal generalization mechanism.

2D normalized target-distance distortion: median 9.552, 90th percentile 61.112, 99th 641.761, on 1002 valid queries; 22 zero-radius/zero-coverage queries excluded explicitly.

3D normalized target-distance distortion: median 3.334, 90th percentile 18.770, 99th 377.430, on 1002 valid queries; 22 zero-radius/zero-coverage queries excluded explicitly.

The target-distance diagnostic divides distances by each map’s own 15-neighbor radius, so a common translation, rotation or scale change alone cannot explain it. Coordinate error by itself is not sufficient evidence of ranking loss; retained-neighbor and actual source-recovery readouts provide separate observations.

No confirmation or promotion is assessed. Scope is the existing small-network recipe and development population; no family-wide rejection follows.
