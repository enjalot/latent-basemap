# Teacher losses and propagation: fitted learning does not ensure a useful global map

Two independent student rosters are complete. Changing the teacher loss does not solve the global transfer failure in this small-context recipe. Propagation produces a measurable coarse/fine broad-budget tradeoff, while every tested target remains far below the frozen parent’s global recovery.

[Teacher-loss registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/teacher-student-screen-v1.json) · [Teacher-loss report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/teacher-student-screen-v1.json) · [Propagation registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/propagation-student-screen-v1.json) · [Propagation report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/propagation-student-screen-v1.json) · [Target/component audit](/data2/latent-basemap-research/basemap-design-space-20261027/reports/propagation-student-preparation-v1.json).

## What did we test?

The teacher roster holds shared two-level architecture, initialization, original teacher outputs, sampled pairs/triples, anchor penalty and16,384 successful updates fixed. It compares direct native source-affinity supervision, aligned coordinate MSE, normalized-distance Huber and relative-distance/angle supervision. All arms pass exact model/optimizer checkpoint replay. The native control uses the same context sampler as the teacher arms; it differs from the earlier global native P1-A sampler. The extra angle arithmetic is reported rather than called identical FLOPs.

Propagation reuses that exact native control and its already charged fit. Three new models replace only the sampled pair target: t1 at both levels, the arithmetic mean of t1/t4/t16 affinities at both, and t16 medium/t1 fine. Unit-normalized128-group signatures become affinities through exp(−(1−cosine)/0.1). The temperature stays fixed. Original graph construction and signature spending remain distinct from these new fits.

## Teacher loss changes fitted behavior

Final global B15, in percent, on1,024 exposed queries against1M fixed references:

| Supervision | Medium | Fine |
| --- | ---: | ---: |
| Frozen parent |2.637|2.637|
| Native context source |0.065|0.215|
| Coordinate MSE |0.085|0.137|
| Distance Huber |0.234|0.163|
| Relative-distance/angle |0.098|0.072|

All six final teacher-loss versus native-control useful0.5 pp margins are excluded with the registered99.1667% intervals. Huber medium improves by0.169 pp [0.059,0.293] relative to the very weak matched native control, below the useful margin and below the frozen parent. This is not a reusable-map improvement.

Fitted context behavior is different. The relative-distance/angle student reaches79.79% B15 in the small fit-view0 contexts, gaining **11.81 pp [10.49,13.07]** against the parent. Its held validation-context fitted recovery instead loses **5.89 pp [−6.88,−4.88]**. Fitted-view0 anchor recovery improves6.61 pp [4.22,9.01], but the validation-anchor difference is−8.91 pp [−11.25,−6.61]. These95% intervals resample128 selected context anchors; they are not global or independent confirmation intervals.

At medium scale, relative-angle supervision preserves more fitted recovery than Huber, but still loses3.28 pp [−4.66,−1.87] against the parent on fitted contexts and14.43 pp [−15.37,−13.50] on validation contexts. Huber reduces fitted normalized relation error from0.2374 to0.0976 while lowering fitted B15 by11.58 pp. The surrogate mismatch seen in P1-B survives the matched loss roster. The relative-angle objective can improve fitted retrieval while worsening this particular Huber metric, which also shows why one surrogate is not a universal quality measure.

The common failure could include limited supervised support, inconsistent placement across local contexts, inadequate preservation outside those contexts, and the fixed residual bound. The current comparison does not identify a single cause. The completed trained-identity diagnostic freezes256 evenly spaced identities from the actual fit-view0 reference union, then scores their saved models against the unchanged1M held-out references. Parent B15 is4.115%; all eight student/level endpoints are0.078–0.625%. Every student-minus-parent interval is negative at the registered99.375% confidence. Huber medium loses3.490 pp [−4.661,−2.396], and relative-angle fine loses3.932 pp [−5.078,−2.891]. Unseen query identity alone therefore cannot explain the failure. Unseen reference placement, cross-context geometry and residual constraints remain unresolved. This is a selected training diagnostic, not independent confirmation. [Registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/trained-query-diagnostic-v1.json) · [Report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/trained-query-diagnostic-v1.json). No unchanged loss rerun is justified.

## Propagation exposes a target and budget tradeoff

At final checkpoint, global B15 remains0.098–0.234% across propagation endpoints, versus the parent’s2.637%. All six distinct-scale useful B15 margins are excluded. Broader budgets retain information that this tight gate misses:

| Target policy | Medium B2000 | Fine B2000 |
| --- | ---: | ---: |
| t1 at both |7.21%|7.14%|
| Mean target at both |12.91%|13.24%|
| Distinct t16/t1 |18.87%|8.43%|
| Native context-source control |8.93%|22.02%|
| Frozen parent |61.53%|61.53%|

Distinct versus averaged targets gains **5.96 pp [4.48,7.50]** at medium B2000 and loses **4.81 pp [−6.26,−3.36]** at fine B2000. These are secondary fixed-model intervals at99.1667%, not a new promotion gate. The joint model changes the frontier even though it does not produce a useful global map in this recipe.

## Target quality and small components

The new target audit includes256 fixed giant-component queries plus all36 rows from the two small components, against16,420 training-graph references. The combined292-query mean deliberately overrepresents small components and must not stand in for the corpus.

On the256 giant-component queries, first-grouping unit-signature B15 rises from0.104% at t1 to0.443% at t4 and12.865% at t16. The second grouping gives0.234%,0.495% and12.422%. Longer signatures therefore carry more source-neighbor signal in this conditional training-graph retrieval task. This is separate from reusable2D student quality.

Every small-component row is retained. Exact18×18 lazy powers agree with savedFP16 probabilities to at most0.000241. At t16, one component’s median cosine distance falls to roughly0.00012, yet its source recovery is high when all its neighbors are available. Near-stationarity is not by itself proof of useless rankings; numerical margin and population scope matter.

The fixed target mapping changes affinity prevalence strongly: sampled medium pairs average about0.0049 at t1 and0.6993 at t16; fine pairs average0.0049 and0.7217. A fixed temperature therefore varies attraction strength as well as relationship ordering. The initial roster does not separate these effects. Stationary centering or training-only temperature calibration would require a new hypothesis and identity, not a retrospective repair to the original result.

## Does lower propagation loss establish useful relation fitting?

A bounded saved-model diagnostic compares Bernoulli KL on fixed sampled pairs against both the parent and a constant predictor using each target’s training mean. The constant is an information baseline, not an embeddable2D map. At t1, validation KL falls by about92% relative to the parent, but every fitted and validation student remains worse than its constant baseline. For example, medium t1 fitted KL is0.0717 versus parent1.1933 and constant0.0244. Averaged-target medium fitted KL is0.1696 versus constant0.0171.

The distinct t16 medium student reduces fitted KL by36.0%, but validation reduction is only1.61% [−1.50,4.79]; its validation KL is1.0702 versus constant0.1043. Large parent-relative loss reductions alone do not establish pair-specific usefulness, especially when target prevalence changes with propagation time. This does not prove prevalence is the sole cause or that a constant is a realizable map. A centered or training-calibrated target would be a new experiment. [Diagnostic registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/propagation-fit-diagnostic-v1.json) · [Report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/propagation-fit-diagnostic-v1.json).

## What changed and what remains open?

Useful local teachers and valid propagation targets can yield informative fitted behavior without a useful reusable map. Changing coordinate versus relation losses does not remove the present transfer problem. Distinct propagation targets move the broad-budget frontier, so a failed B15 gate does not reject propagation or scale conditioning as families.

Validity is supported by identity/source binding, common schedules, exact restart, full eligibility and numerical witnesses. Mechanism conclusions separate fitted error, local retrieval, unseen recovery and target calibration. Utility remains conditional on one seed, exposed development queries and the stated local/global populations. All quality/tail/coverage/density/movement/cost profiles are retained. Promotion and independent confirmation are not assessed; FineWeb transfer remains untested.
