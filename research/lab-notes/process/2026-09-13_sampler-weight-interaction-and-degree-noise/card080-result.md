# Card080: the sampler advantage is not explained by base weight alone

All60K successful updates completed; independent score audit passed. This card was a diagnostic with no promotion gate.

| Negative policy | Base0.5946 AUC | Base1 AUC | Higher-weight change |
|---|---:|---:|---:|
| Ranked | .274437 | .281903 | +.007466 |
| Uniform | .290827 | .291491 | +.000665 |

The difference of weight effects (uniform minus ranked) is -.006802, paired source-stratified95%CI[-.009261,-.004235]. Uniform stays ahead at both weights; a stronger ranked repulsion partly narrows that gap. This does not isolate a pure sampler mechanism: rank-refresh RNG, adaptive band exposure, AMP skips and the normalized loss denominator remain part of the operational recipe.

Radius interaction +.000864CI[-.005230,.006845] is inconclusive. The new ranked/base1 head has radius correlation .640414 vs ranked/base0.5946 .650883, while B250 rises .771858->.776534; it has lower AUC than uniform/base1 .291491 and no promotion was tested. Quality metrics expose a tradeoff rather than a universal winner.

1114.407 GPU seconds charged, under2400. Single-seed development; exposed250K reference and1800 panel. Original075/077 confirmation and079FAIL remain unchanged. Card081 prospectively tests graph-degree endpoint proposals against matched inverse-CDF uniform and within-source shuffled-degree controls. No public replacement.
