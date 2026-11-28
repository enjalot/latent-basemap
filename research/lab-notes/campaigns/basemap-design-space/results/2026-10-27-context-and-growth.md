# Context supervision and anchored growth

The remaining two fixed rosters are complete. Auxiliary collapse control changes the hidden representation without a useful map gain. Hard old-coordinate anchors, in contrast, yield a useful new-record/movement frontier in the small coordinate growth study. Its coarse insertion baseline and sparse source graph require a bounded diagnostic before scaling.

[Context registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/context-student-screen-v1.json) · [Context report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/context-student-screen-v1.json) · [Growth registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/growth-coordinate-screen-v1.json) · [Growth report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/growth-coordinate-screen-v1.json).

## Context information is not self-consistency

Four models use the same shared architecture, fit-context0/1 intersections, initialization and16,384-update schedule: single teacher target; mean target; mean plus direct source-distance preservation on the displayed coordinates; and the latter plus32D auxiliary variance/covariance control. The added coefficients are fixed from16 training-only gradient probes before new quality outcomes:0.11795 for structure and0.24604 for auxiliary control. No coefficient sweep is performed.

The averaged two-target forward-KL loss and the exact consensus target have the same trainable cross-entropy. Qualification verifies the scalar identity within8.4e−9 and gradients within4.5e−8. Their matched control therefore uses the same consensus checkpoint, explicitly avoiding any claim of a novel consistency mechanism. A pointwise student’s self-agreement is identically zero.

On held validation contexts, consensus versus single-target KL reduction is−0.49% [−1.69,+0.59] at medium and+0.06% [−2.22,+2.32] at fine. The registered10% mechanism margin is excluded for this recipe. The target-only consensus improvement from the first diagnostic does not automatically transfer to the student.

Auxiliary control changes its intended representation: validation medium mean standard deviation rises from0.117 to1.059 and effective covariance rank from7.72 to20.08; fine rises from0.065 to0.589 and rank4.99 to8.20. Held-context KL changes only about1%; fine direct source-structure error worsens. All six final useful global B15 margins are excluded. Global B15 stays0.098–0.241% across endpoints versus the parent’s2.637%. Auxiliary anti-collapse behavior is not a map-quality result.

These are one-seed, fixed-teacher results. Held-context intervals resample127/128 anchors; global comparisons use the exposed1,024-query/1M-reference panel. A context encoder, EMA teacher or different calibration remains a distinct, untested method. Stop these unchanged variants rather than sweeping their coefficients.

## Growth uses a real old-only map

The earlier inherited parent could not simulate the small old-only support because it already saw the arrivals. This study instead fits PCA2 and then native free-coordinate updates using only131,075 family-closed old rows. The131,076 arriving rows enter neither old calibration nor its pair sampler. Frozen insertion uses existing old-neighbor weighted coordinates, with the old-only PCA projection as fallback. This is source-aware coordinate interpolation, not a learned insertion network.

The full arrival graph is sparse:31,342 old rows were isolated before arrival;31,381 new rows have no old neighbor for interpolation. All16 charts are touched, and119,881 old rows are within two hops. Global, hard and soft updates therefore use the same full-graph pair events, including cross-boundary constraints. Masking dense optimizer gradients does not count as a work saving.

After frozen insertion, every arm sees the same262,151 references, excluding self, with128 fixed old and128 fixed new audit queries. These are fitted coordinate outcomes, not unseen projection or historical arrivals.

## Hard anchors meet the declared small-study frontier

Final B15 and native old-coordinate drift:

| Policy | New B15 | Old B15 | Old p95 drift |
| --- | ---: | ---: | ---: |
| Frozen insertion |4.792%|12.995%|0|
| Global replay |9.427%|10.156%|4.921|
| Hard old anchors |8.437%|13.906%|0|
| Soft affected updates |9.635%|10.365%|3.336|

Hard anchors gain **3.646 pp [1.302,6.094]** new B15 over frozen insertion. Old B15 changes **+0.911 pp [−0.156,2.040]**, satisfying the prespecified0.5 pp old-quality allowance. Both intervals use the registered99.1667% family adjustment. Every old coordinate is exactly unchanged. This meets the declared useful-new/old-quality/movement contract on this fixed small study.

Global and soft updates gain more new B15 on their point estimates, but their old tight-quality and drift guards fail. The drift allowance was5% of the old map’s p95 radius, or0.700 map units. Soft anchors reduce anchor p95 drift to1.146 versus4.973 for global replay, while unanchored old rows still move substantially. Their improved broad old-record recovery is retained in the full profile rather than erased by the tight gate.

The hard arm reduces new zero recovery from62.5% to42.19%, while old zero recovery rises from19.53% to21.88%. On26 audited fallback arrivals, B15 rises from0 to6.15%, but this small subgroup is not a separate confirmation. Old-isolate recovery is weak and slightly worse under hard anchoring. Stable old coordinates do not guarantee unchanged old neighborhoods because new coordinates can move around them.

The midpoint matters: at8,192 updates, hard new B15 is3.33%, below frozen insertion; it reaches8.44% at the fixed final checkpoint. No favorable checkpoint was selected retrospectively. Optimizer times are about11–12 seconds per arm, with exactly16,777,216 pair events each. Preparation, old-map construction, insertion and evaluation are charged separately; there is no sparse-solver speed claim.

## Why this result needs a diagnostic

Frozen weighted insertion creates35,189 exact coordinate duplicates across the full reference map; hard updating leaves only2. Some gain may reflect repairing severe insertion clumping. The completed deterministic tiny-jitter control moves only new coordinates by at most0.0001 of the old p95 radius. It reduces exact collisions from35,189 to3, but new B15 changes only+0.052 pp [0,0.156]. Hard updates still gain **3.594 pp [1.927,5.417]** against jitter. These95% intervals condition on the128 fixed new queries and one jitter seed. Pure tiny tie-breaking is insufficient to explain the hard-anchor gain; the result does not exclude larger random perturbations or other insertion policies.

Weighted source-edge negative log likelihood supports a source-driven movement interpretation: frozen/jitter/hard cross-boundary errors are0.9993/0.9993/0.8147, and new–new errors are2.1566/2.1566/0.7974. Hard old–old error remains exactly0.1168. Global/soft policies reduce cross-boundary error further while raising old–old error to about0.213. Complete old/new/isolate/fallback tails and source-excess profiles are retained. [Diagnostic registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/growth-collision-diagnostic-v1.json) · [Report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/growth-collision-diagnostic-v1.json). The original useful-growth gate is unchanged. A larger support study now merits an artifact audit and prospective cost forecast.

Validity is supported by old-only calibration, family closure, unchanged source graph, exact restart and hard-anchor immobility. Mechanism evidence separates permitted movement, anchor effects and insertion failures. Utility is a scoped fitted-coordinate frontier. Promotion, reusable distillation, full-scale transfer and independent confirmation are not assessed.
