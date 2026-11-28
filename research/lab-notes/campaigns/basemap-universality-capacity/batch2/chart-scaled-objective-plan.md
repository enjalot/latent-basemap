# One training-only calibration of the ordering loss

H43 is a new, bounded hypothesis after H41/H42. H41's0.01loss harmed quality and contracted the charts; H42 showed that its objective prefers a constant point over H25 in every parent. The old result remains unchanged.

**Intervention.** Keep H41's exact function, initialization, normalization,737,856 labels, two fixed pair banks, probabilities, temperatures, query RNG301021, pair RNG301041,16,384 updates, Adam/cosine schedule and gradient clipping. Change only the ordering-loss coefficient. No continuation from the H41 final model and no depth/piecewise combination.

**Fixed training-only rule.** beta=0.1×(best constant training MSE−H25 training MSE)/(H25 training pair BCE−log2), using equal means over the16 parents. This is derived from existing teacher labels and H25's full training-bank predictions. Neither H41 candidate predictions nor query metrics enter the numeric formula. The resulting coefficients are **0.000022988212628355184 OpenAlex** and **0.0000004904855671147275 MONET**, frozen before new updates. The factor0.1 is prospectively fixed; no subsequent coefficient sweep is scheduled.

The hypothesis is that removing the incentive to prefer a constant over H25 will preserve useful geometry while allowing some ordering supervision. A continued failure would show that this calibration does not resolve the earlier failure. It would not reject the entire objective family.

**Validity and readouts.** Reuse the exact qualified H41 pair banks; no new neighbor construction. Run the original numerical qualifier at each actual coefficient, including exact model/Adam/both-RNG continuation, original query-stream parity and explicit zero-coefficient MSE/gradient controls. Reproduce H25 initialization and the full original training summary. Keep all source-quality, teacher-fidelity, radius-cohort, movement and whole-arrival cost profiles. Add a paired new-minus-H41 comparison as a mechanism readout. This is an exposed-development continuation, with no fresh confirmation or replication.

**Gates.** New-minus-H25 must meet the original B15 lower bound>0.5pp, B2000 lower bound≥−0.5pp and zero-B15 upper bound≤1pp. Teacher preservation remains separate: B15/B250/B2000 lower bounds≥−0.5pp and zero-B15 upper bound≤1pp. New-minus-H41 is secondary and adds no gate. Same1M references,5120 query pack,1024 exposed density families and1024 calibration positions.

**Bounds.**1.239 GPU-stage hours,8.228 CPU-core hours,0.135GiB new stage/metadata reservations. One120s GPU qualification; per dataset60s CPU exact-bank reuse,1200s GPU fit,600s GPU projection,600s CPU score,180s CPU movement,300s CPU comparison and300s GPU performance. Original4×cost gates, fit/numerical cutoffs and36-hour deadline remain. No unchanged retry or further lambda adjustment.

New storage reservations use known uncompressed shapes: two22,153,237-byte checkpoint copies fit0.042GiB;12,122,880 raw projection bytes plus headers fit0.012GiB;1,728,080 score-array bytes plus under76kB profile metadata fit0.002GiB. Old bounds are untouched. Before admission, require actual storage plus every unfinished full reservation,0.2GiB closeout and0.050GiB simultaneous materialization to fit6GiB. The verified H41 retirement preserves both RNGs, all final models, pair banks, query arrays and scientific evidence; immediate continuation of the retired optimizer is unavailable.

**Scope.** H43 changes one coefficient rule at the same additional input work as H41. H25 itself uses less training computation. Results remain conditional on fixed fits and exposed roles; no universal transfer, genuine learned-scale sharing, optimal coefficient or promotion is established.
