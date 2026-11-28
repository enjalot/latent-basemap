# What the complete scaling ladder says

November 07, 2026, 12:05 PM EST. Root interpretation adopted after independent claims review.

**Capacity helps some unseen detail; the point estimates show diminishing returns from longer training, which does not close most of the gap in this ladder.** MONET benefits more consistently than OpenAlex. At the largest width, the final increase from131,072 to524,288 updates has no positive lower bound for true B15 in any of the four source/tier cells. This does not rule out other schedules, architectures, more capacity or different losses. Length here changes both update count and cosine-schedule stretching. Diminishing returns is a descriptive reading of this matrix, not an equivalence or formal plateau test.

The registered aggregate rule selects P16_U16, with34,231,200 resident learned parameters and524,288 updates. Its score0.101870094 narrowly exceeds P16_U4’s0.100050589. This is a common exposed-development score winner, not demonstrated superiority at every tier or metric. P16_U4 has the higher MONET4M B15 point estimate. The selection is not adjusted for winner bias.

The table uses fine level64, global visibility and the development panel. Recovery and retention percentages use target mass15; gap-closure percentages use the paired original teacher-minus-baseline recovery gap.

| Dataset / refs | Fresh C2 B15 % [95%] | Selected B15 % [95%] | Dense teacher B15 % [95%] | Baseline B15 gap closed % [95%] | Selected teacher B15 retention % [95%] | Selected B2000 % [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex / 2M | 0.350 [0.298, 0.409] | 0.553 [0.485, 0.623] | 6.597 [6.265, 6.945] | 3.257 [1.925, 4.545] | 0.452 [0.394, 0.516] | 27.041 [26.174, 27.902] |
| openalex / 4M | 0.246 [0.202, 0.293] | 0.312 [0.264, 0.365] | 4.907 [4.629, 5.195] | 1.432 [0.036, 2.840] | 0.200 [0.164, 0.239] | 20.275 [19.513, 21.025] |
| monet / 2M | 0.757 [0.677, 0.840] | 1.929 [1.792, 2.074] | 12.639 [12.169, 13.108] | 9.863 [8.679, 11.099] | 1.577 [1.453, 1.702] | 52.201 [51.011, 53.415] |
| monet / 4M | 0.415 [0.356, 0.475] | 0.996 [0.905, 1.092] | 9.283 [8.900, 9.668] | 6.553 [5.392, 7.721] | 0.811 [0.729, 0.894] | 44.873 [43.700, 46.048] |

The gap-closure denominator is the original teacher minus fresh C2 B15, paired within each bootstrap draw. None of the ratio denominators were nonpositive. These percentages describe recovery-gap closure, not causal attribution.

Capacity gains are conditional on the horizon. At4× updates, P16−P4 raises both true B15 and teacher retention with positive paired lower bounds in both MONET tiers; the corresponding OpenAlex changes remain unresolved. At16× updates, the P16−P4 point changes are positive for both metrics in all four cells, but joint positive lower bounds hold only at2M references. Longer training did not erase the observed width advantages in this ladder, and neither axis gives a uniform resolved tight-detail gain across the matrix. All adjacent differences, including losses and unresolved effects, are in scaling-learning.md.

## Head reconstruction and unseen detail

The original-conditioning diagnostic uses training labels and routing for A, and existing insertion labels/routing only for query measurement. All product scores still use the frozen learned router. It was not used to choose models, coefficients or horizons.

| Dataset | Cell | All-A fine normalized MSE | Development fine normalized MSE | Training improvement versus baseline | Development improvement versus baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| openalex | P1_U1 | 0.012747494 | 0.013197449 | 1.00× | 1.00× |
| openalex | P4_U4 | 0.0023356473 | 0.0084802422 | 5.46× | 1.56× |
| openalex | P16_U4 | 0.00065194912 | 0.0074583439 | 19.55× | 1.77× |
| openalex | P16_U16 | 4.6114406e-05 | 0.0081012187 | 276.43× | 1.63× |
| monet | P1_U1 | 0.0070974309 | 0.0073355087 | 1.00× | 1.00× |
| monet | P4_U4 | 0.0011869839 | 0.003746934 | 5.98× | 1.96× |
| monet | P16_U4 | 0.00042935937 | 0.0030925006 | 16.53× | 2.37× |
| monet | P16_U16 | 2.9720119e-05 | 0.0032921189 | 238.81× | 2.23× |

Training reconstruction improves much faster than exposed-query reconstruction. This is consistent with a generalization or target-function limitation under this architecture and recipe; it is not proof of irreducible noise or a unique cause. All-A means are population weighted and differ from the equal-parent-sum fitting objective. These error summaries are descriptive rather than confidence intervals. The fitted-A overlap and other panels remain separate in reconstruction-learning.md.

Learned-routing relative vector errors remain much larger than the original teacher top15 radii. Route-correct query strata also retain low B15; reference routes can still differ, so those strata do not isolate a causal routing effect. Original-conditioned MSE is a diagnostic, not an alternative deployable function or an oracle quality bound. Request packages remain self-contained, with no source-neighbor lookup.

## Next question

The required paired continuation tests whether explicit local geometry improves both true B15 and teacher retention beyond coordinate continuation from the selected checkpoint. A-only coefficient calibration and all four fits are registered in decisions/04-selected-pair-round.md. Follow-up choice remains undecided until that round is complete.

All intervals above are pointwise95% whole-family bootstrap intervals over the exposed development families, conditional on one fitted seed. They do not establish seed robustness, independent confirmation, simultaneous significance or navigation success. Both sources retain2M A support,2M/4M references and the same panels and budgets. The complete six-budget tables and all profiles/contrasts are linked from scaling-learning.md.
