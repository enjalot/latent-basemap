# Compact2 scaling ladder and adaptive policy — pre-outcome registration

Goal: distinguish coordinate-student capacity, optimization length and local-objective limitations behind the dense-teacher/student B15 gap. The product is a fixed vector-to-map function with C2's frozen learned router. Native layouts are targets only. No source-neighbor search at request time.

## Population, targets and outputs

Use both OpenAlex and MONET in every comparison, the same 2,000,000 A support rows, original dense fine 2D teacher labels plus unchanged coarse labels, frames and canonical embeddings. Input bindings and inherited provenance are in inputs-v1.json. MONET retains known disjoint 6M PCA exposure plus 2M support; upstream encoder exposure remains unknown. The exposed query pack has 6,656 rows: development [0,4096), fitted_A [4096,4608), fitted_B [4608,5120), fitted_C [5120,5632), calibration [5632,6656). Sealed rows 255000+, confirmation sets and predecessor reserves remain closed.

Every fitted cell retains query, all 2M training and all 4M reference coordinates at levels 16/64, model.pt, heads.pt, frames and a standalone learned-routing package. Use 2M and 4M prefixes of the same coordinate artifact. Score all six budgets (15,250,2000, half-up 0.01%,0.1%,1%), both levels and global/owned views, identical source-cosine truth with fractional mass15, stable-ID self exclusion and fractional rank ties. Primary quality inference is fine level64/global/development; other panels and ownership views remain visible. Report B15, B2000 and teacher retention for every cell, full six-budget source/teacher recovery, zero B15, coverage, inverse90 tails, original same-child/sibling/outside-parent components, coordinate-error and error/local-radius diagnostics by panel. Route-correct strata are descriptive, not causal effects.

Teacher retention always uses the original teacher's frozen deterministic distance-then-stable-ID top15 for that tier/level/view. In owned scoring, the learned router changes eligibility but never teacher targets or mass15 denominator; excluded targets get zero. Original ownership defines the component categories. Zero-recovery and route accuracy percentages use query counts, recovery/retention use target mass15.

Intervals reuse the exact prior 8,192 whole-family bootstrap draws over sorted 4,096 development families (PCG64 seeds 20261166/20261167, percentile indices204/7987), paired for contrasts. Pointwise, one fitted seed, exposed adaptive-development inference only; no simultaneous, seed-robustness, confirmation or navigation claim.

## Complete 3 × 3 capacity/update ladder

Freeze the already-fitted C2 router (279,104 parameters) separately per source. Coordinate heads retain the 16-parent bank, child tokens, two GELU hidden layers, alternating coarse/fine tasks, normalization and display frames. Width changes both hidden layers. Nominal capacity refers to total resident learned parameters including the fixed router; frames and runtime bytes are separately reported.

| Capacity | Width | Coordinate parameters | Total learned parameters | Actual total ratio |
| --- | ---: | ---: | ---: | ---: |
| P1 | 128 | 1,860,256 | 2,139,360 | 1.000000 |
| P4 | 428 | 8,273,056 | 8,552,160 | 3.997532 |
| P16 | 1118 | 33,952,096 | 34,231,200 | 16.000673 |

Each width is independently trained from the registered initialization at U1=32,768, U4=131,072 and U16=524,288 optimizer updates. No shorter checkpoint substitutes for an independently cosine-scheduled cell. Use seed42 for weight initialization, seed142 for tokens, original per-parent fan-in uniform initialization and original token initialization. Original 32,768 event batches repeat cyclically for longer fits: all widths/horizons share the same prefix, 16 parents ×256 rows per update, exactly half coarse and half fine. This changes training length and schedule stretching, not data population. Repeated batches are disclosed. Coordinate MSE only. Adam (0.9,0.999), epsilon1e-8, no decay, cosine LR0.001→0.00001 over each cell's entire horizon, global gradient norm clip5. Original training ownership remains fixed while inference uses learned routing; this is the C2 baseline's train/inference contract.

The P1/U1 fit must reproduce the predecessor's learned package coordinates after running; a mismatch is a harness investigation, not a scientific result. Persist initialization/event/target bindings and full update counters, label occurrence counts, final models and restart states. Fit first, verify afterward. Hardware/numerical implementation fixes must preserve the recipe and be charged.

First fit two configurations on both sources: P1/U1 and P16/U1. These four scientific cells are the cost probes, not disposable short fits. Measure actual fitting GPU-stage wall time and optimizer-loop time, then write a forecast for all remaining cells, projections, scoring, the required neighborhood comparison and adaptive reserve before admitting the rest. The 18-fit ladder is mandatory unless an explicit measured resource conflict requires a documented repair/reforecast; no unfavorable outcomes remove cells.

## Claims and best-cell selection

Report all adjacent capacity contrasts P4−P1/P16−P4 at each horizon and adjacent horizon contrasts U4−U1/U16−U4 at each capacity, plus each cell minus P1/U1, for both sources/tiers and all profile metrics. Report absolute teacher gap and fraction of that gap closed. Capacity or length is supported as useful only to the extent true B15 and teacher retention rise together; B2000 and failures remain visible. Positive point estimates with overlapping intervals are unresolved. A plateau at this ladder does not establish an impossibility theorem or identify a unique cause.

Select ONE common capacity/horizon for both sources by the largest arithmetic mean, over both sources and both reference tiers, of true-B15 divided by that cell's original dense-teacher B15. Ties within 1e-12 use mean teacher-B15 retention, then fewer learned parameters, then fewer updates. Selection uses the exposed development panel; selected-cell estimates and later adaptive fits are exploratory and their intervals do not correct selection bias. The selected cell and score table are written before the neighborhood comparison starts.

## Real neighborhood objective and adaptive follow-ups

Required next round: from the selected cell, compare a matched MSE continuation with an explicit teacher-neighbor-pair objective retaining a coordinate frame term. Exact pair construction, loss, coefficient, continuation schedule, paired control and cost forecast will be registered and independently reviewed before either continuation is launched. Teacher pair construction uses A-only labels and never development or reference truth. Retain MSE controls; this is not another density-weighted point loss. Both sources, tiers, panels and budgets stay unchanged.

After each completed round, write a dated decision before launching any adaptive fit. State the observed ambiguity, the next fit's falsifiable prediction, both-source matched control, complete update horizon and measured cost forecast. If scaling still produces meaningful joint gains, consider a larger/longer cell. If it plateaus or overfits, test a distinct neighborhood-loss or optimization/generalization hypothesis. No unchanged filler fit. Adaptive choices are not independent confirmation.

Target 5–7 GPU-stage hours of useful fitting; inherited hard ceilings remain 8 total GPU-stage hours and 40 numerical CPU-core hours, including preparation, fitting, projection, scoring, repairs and verification. The controller tracks fit-stage time separately from total GPU-stage time. Stopping before 5 fitting hours requires a written measured forecast explaining why affordable next fits cannot change the conclusion; remaining hours alone are not a scientific stopping rule. Keep room for the required pair comparison and consumers. All numerical jobs run under systemd-run --user, nice19, single-thread BLAS, affinity and aggregate quota at most8 cores. Keep /data and /data2 above60GiB free, with61GiB admission guard, no source cleanup. No commits or pushes.

Independent review covers registrations and scientific claims only. Root owns implementation, execution and post-run verification. No new arm launches before its registration is reviewed; no final claim is promoted without scalar-claims review. Report failures, measured totals and all user-facing times in EST.

## Pre-outcome precision amendment A1

For each source/tier, true-B15 teacher gap is `teacher_B15 − cell_B15`, and fraction of the baseline gap closed is `(cell_B15 − fresh_P1_U1_B15) / (teacher_B15 − fresh_P1_U1_B15)`. These use original fine/global/development source recovery. Do not clip negative or above-one values. Teacher and both students use the same exposed families in each inherited bootstrap draw; ratio intervals use the paired ratio in each draw, not ratios of interval endpoints. A nonpositive bootstrap denominator is undefined and its count is reported; do not drop it silently. The teacher denominator and original baseline values are also shown. This is gap closure in recovery, not a causal attribution percentage.

P1/U1 reproduction checks run after its full fits/projections, before admitting remaining ladder cells: compare all saved query (6,656), training (2M) and reference (4M) routes and both-level coordinates against predecessor C2 LEARNED. Routes must agree exactly; coordinates must pass absolute1e-5 plus relative1e-6 per component. Report maximum deviation and exact-equality fraction. Compare saved head tensors and full horizon/event bindings too; a discrepancy triggers harness investigation rather than a scientific result or a replacement baseline. Calibration serving checks use original positions [5632,5696), including singleton, batch, reverse and duplicate placements; use the same tolerance and report exactness.

inputs-v1.json preserves inherited fields under explicit predecessor names. Current campaign creation time, registration binding and prior input-manifest binding are separately named. Historical creation/registration hashes are not represented as bindings to this amended card.
