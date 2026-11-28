# Independent C3 registration review

Reviewed 2026-11-06 22:06 EST. **Decision: core design passes; three precision amendments required before C3 outcomes.**

Scope: only `registrations/C3-v1.md`, using the previously reviewed common population and inference definitions. No implementation, numerical artifacts or outcomes were inspected.

1. Define `mean_endpoint` in the coordinate anchor: which anchor/positive/negative endpoints enter, whether repeated occurrences are counted, and whether the squared norm sums the two coordinate components. This determines the registered relative loss weight and must be identical by rule across arms.
2. Make the success rule explicit as SIB minus OWN. State whether increased sibling B2000 means a positive point estimate, a positive paired lower bound, or separate point-positive and interval-supported labels. Keep the same-window B15 lower-bound condition and all four source/tier cells. Report partial/unresolved cases without calling them a general success.
3. Clarify whether the median defining `s_p` includes zero distances. If it uses strictly positive distances, define the empty-positive-set fallback. The existing floor is sufficient if the median is over all directed edge distances, including zero.

The matched continuation is otherwise identifiable. Both arms share initial dense layouts, trainable coordinates, fixed routing/frames/insertion, anchor events, negatives, optimization and update count; replacing an owned positive by an available sibling positive is the only treatment. The same-parent negative sampler does not make OWN a strictly within-child objective, so describe the contrast precisely as owned versus sibling-substituted positive supervision with common parent-wide repulsion. Limited sibling availability is handled by retained fallback anchors and declared exposure counts, rather than changing the population.

The A-only graph intervention avoids evaluation supervision and defines the bounded relationship scope. Full-mass category accounting, SIB−OWN and both arm−baseline contrasts, all six budgets, both datasets/reference tiers and all five panels allow gains and damage to be assessed together. Frozen original ownership avoids relabeling a sibling improvement. Native-map gains cannot establish that a compact student can learn those gains; the registration correctly makes no such product claim.

The 0.5-point same-window margin is a prospective acceptance tolerance, not proof of exact preservation. Lower seam disagreement is correctly excluded from success. Conditional pointwise family intervals, one recipe, one seed, and fixed work support an exploratory intervention conclusion only. The 2 GPU-stage/10 CPU-core hour envelope includes new graph preparation, fitting, insertion/scoring and failures and remains subject to the campaign aggregate limit; no measured-cost verification was performed.

No change to the treatment, event count or scientific roster is requested. The three definitions above can be fixed without adding a tuning arm.
