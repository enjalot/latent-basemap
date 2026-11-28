# Card016 independent review

**The negative result is supported.** All three compact heads fail the frozen compression-quality and frame-replacement gates. The independent CPU audit passes 1,001 checks, including four model-file identity checks. No score or scoring-code changes were made. The main numerical run used two threads, 1.43 GiB peak RSS, and 4.01 seconds. Receipt: `card016-score-independent-audit.json`; reproducible main audit: `audit_card016_independent.py`.

| Endpoint | Equal-nine B250 | Equal-nine B2000 | Continuity | Mean / p99 native movement, fixed-radius units |
|---|---:|---:|---:|---:|
| Original teacher | .75225 | .86747 | .84246 | — |
| Compact MSE | .30876 | .71961 | .84642 | .05608 / .58632 |
| Compact L1 | .51284 | .80187 | .84667 | .03914 / .51458 |
| Compact L1 + prior | .50532 | .80290 | .84770 | .03877 / .53585 |

L1 is much better than MSE at this architecture and dose, but remains 23.94 percentage points below the teacher at B250 (paired 95% CI −24.47 to −23.41 pp). Its largest-radius deciles 8–10 lose 32.42 pp in aggregate. Modestly higher continuity is compatible with substantial loss of neighborhood retrieval and does not rescue the compression gate.

The prior lowers B250 relative to L1 by 0.751 pp (CI −1.155 to −0.368 pp). Its apparent 11.3% excess-spill reduction falls short of the 30% bar and has a difference CI spanning zero. Both treatment exposure and nonzero sampled prior gradients were recorded. This is an honest tested negative for this prior recipe, not an inactive treatment or a claim that density priors cannot work.

**The efficiency result is real within its measured scope.** Each student has 2,230,530 parameters versus 14,168,578 (15.74% as many). The recorded FP32 resident-input benchmark gives about 6.36–6.37× model-only throughput. It includes converting student normalized outputs back to the teacher's native coordinates. The timing arithmetic, counts, code path, actual model-file hashes, and three-repeat medians check out; this CPU audit did not rerun GPU timings. The benchmark excludes feature reads, transfers, normalization and coordinate writes, so it is not a measured 100M end-to-end speedup.

**Numerical checks.** Recomputed all equal-source means, source means, decile means, sparse and continuity guards, movement, density/spill identities, and source-stratified paired CIs. Direct FP64 map ranks at one fixed query per source for each head agree with saved recall at all six budgets; encoder-k15 truth agrees at three fixed queries against the complete reference. Recomputed the full 1,800-query continuity panel. Independently projected 32 fixed queries for every head using the same normalized FP32 features; all saved coordinates match exactly. Explicit `(normalized_output - .5) * span + center` conversion agrees. Query/reference IDs are disjoint. The source weights correctly give each of nine cohorts equal recall weight despite unequal counts; movement/spill keep empirical mixture weights as declared.

## Recommendation: a short continuation can test undertraining cheaply

The curve does not yet establish a capacity limit. L1 development MAE at 1K/5K/10K/20K is .01964/.01098/.00838/.00732. It improves another 12.7% in the last doubling; MSE also falls from .0005315 to .0004715. The corresponding L1 interval took about 13.5 seconds, and the full 20K fit about 27.3 seconds. These are coordinate errors on the 50K five-source training-development holdout, not recall dose curves on the nine-source instrument; no retrieval improvement with dose has yet been demonstrated.

Recommend one explicitly admitted L1 continuation from the saved full 20K optimizer/RNG state to 80K total, preserving the objective, LR, features and batch stream, with fixed 40K/80K checkpoints and no adaptive endpoint selection. The incremental 60K fit extrapolates to about 81 seconds at recorded throughput; allow a small fixed cap such as five GPU minutes for load/checkpoints/canary. Score both prospective checkpoints on the same instrument, retain the failed 20K endpoint and all original gates, and do not add the prior. This would isolate extra optimization at the current model size at very low cost. It is a recommendation, not a launched job or new allocation.

Before declaring a size limit if that continuation plateaus, compare fit versus development residuals on fixed existing rows and examine map-radius-relative error; absolute coordinate MAE can improve without resolving fine neighborhoods. A later matched pairwise-neighborhood distillation objective would test geometry, while a larger student with the same L1 objective would test capacity. Those are distinct interventions and should not be bundled. The sigmoid bound has not been implicated here: all evaluated teacher queries are within the fit-derived [0,1] grid. These observations do not identify a cause of the full-corpus bands, establish global prevalence, or license replacing a demo head. The reserved 10K confirmation set remains untouched.
