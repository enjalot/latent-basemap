# Efficiency pilots: follow up the promising results, correct the verdicts first

**Machine:** gsv
**Assets:** [audit evidence](2026-09-08_efficiency-followup-audit.json); [original proposal](../../guides/plan-global-map-efficiency-experiments.md); [execution log](2026-09-08_efficiency-tranche.md); pilot receipts `gsv:/data/latent-basemap/sandbox/exp-{a,b,c-quality,d}/`.

Owner requested a review of the proposed experiments' results and whether follow-ups are warranted. All four pilots ran. The execution log's headline—C adopted, B safe, A/D stopped—needs qualification. This review inspected receipts, the executed source revision, current production code, and cheap CPU diagnostics. No GPU training/projection or scheduling change was made.

## Decisions

| Experiment | Recorded result | Audited interpretation | Next investment |
| --- | --- | --- | --- |
| A: alternating coordinates/head | Direct 0.8596, teacher-regressed head 0.5825, alternating 0.2067 at B=2000 | **Invalid negative result:** alternating coordinate optimizer owned the wrong tensor | Fix is prepared and CPU-tested; fund one bounded corrected pilot |
| B: original-graph compression | Full/PCA768 v2 recall 0.8587/0.8579; PCA384 0.8515 | Strong aggregate compression evidence; **all-cohort preservation is unverified** because the gate computes the wrong quantity | Rescore matched cohorts and validate saved preprocessing before scaling |
| C: grouped negatives | Standalone grouped+unique microbenchmark 1.42×; v2 quality delta +0.0016, maximum source loss 0.0058 | Promising candidate, **not an established production speedup**; deployed grouping omits unique-endpoint forwarding | Complete the optimization, then test actual rank-negative training |
| D: local residual | Diffuse +0.0003 local recall; compact −0.0044 | No useful gain in these pilots; some seam metrics are mislabeled | Defer more GPU spending; repair instrumentation before revisiting |

All quoted quality numbers are recall of original-space k=15 neighbors with B=2000 candidates from the shared 250K reference, except explicitly labeled own-truth ladder scores. B=250 is also available in original pilot receipts; promotion scripts largely use B=2000. Preserve both scales of inspection in follow-ups.

## A did not optimize the alternating coordinates

In `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/exp_a_train.py`, the alternating arm creates a new `Z`, but its new `optZ = Adam([Z], ...)` expression was accidentally placed after a comment marker on the same line. The live optimizer still referenced the earlier fixed-teacher tensor. This is also present in the run's historical source at commit `1fc6d37`; it is not a later edit inferred from a stale result.

A CPU execution of the actual initialization AST confirmed that the optimizer does not contain the new tensor. Three nonzero-gradient steps moved it **exactly zero**, while its uncleared gradient norm accumulated from 4.835 to 9.670 to 14.504. The run log independently shows alternating `Z.std` staying at 10.000 through outer steps 0, 20, 40, 60 and 80. The arm effectively fitted an unchanged PCA initialization; it did not execute the proposed alternating algorithm.

Consequently, withdraw the inference that the 0.2067 result rejects alternating optimization or proves the head's inductive bias is the cause of success. The fixed-teacher head's 0.5825 remains a poor result for that particular recipe and budget. It does not identify a universal free-coordinate ceiling: free-Z retrieval was not independently scored, optimization was finite, and a small training-coordinate discrepancy does not determine held-out generalization.

The review repaired optimizer ownership, added a runtime identity assertion and a CPU regression test that executes the actual initialization block and checks movement, gradient clearing, and preservation of the old teacher tensor. The test passed. It also corrected A's promotion logic to compare **the same cohorts**, and require the quality-improvement route to meet the recorded wall-time bound. Existing receipts remain unchanged. No corrected GPU result exists yet.

**Follow-up A1 — cap 1 GPU hour.** Before the full pilot, verify on a short canary that Z actually moves, its gradients clear, loss and coordinates remain finite, and the penalty's gradient scale is recorded. Save the initialized Z, intermediate targets, deployed heads and preprocessing. Run the corrected alternating arm with a comparable direct control and fixed-PCA regression control. Include coordinate optimization, head refreshes and regression in timing. The old run lacked persisted A heads, so do not assume its scalar control permits every later rescore. Use at most two penalty schedules; preserve the original quality/time promotion criteria. An actual negative ends this branch for now. This rerun repairs an invalid test; it is not evidence the hypothesis will succeed.

## C's measured speedup is not wired into production

The standalone microbenchmark computes `unique(src ∪ dst)`, forwards each unique row once, and gathers coordinates back into pair order. With four negative tails per source it measured 93.7 versus 66.0 updates/s, approximately **1.42×**. Plain deduplication measured 0.977× and was not useful there. The timed steady sections lasted about two to three seconds; the microbenchmark is a candidate screen, not a complete time-to-quality experiment.

The production adoption in `DeviceEdgeSampler` changes which source IDs are repeated. The loader still returns full source and destination feature batches, and `core.py` forwards all endpoints separately or concatenated. Neither production branch implements the microbenchmark's unique-row forward/gather step. Repeated inputs still undergo repeated neural computation. Grouping might affect gathers/cache behavior, but the demonstrated neural-work reduction is missing.

The standalone quality trial also forwards all endpoints. Its two 20K-step training times were **926.9 seconds ungrouped and 926.5 seconds grouped**, essentially equal. This can support a quality comparison of the sampling distributions. Combining it with the separate microbenchmark does not establish the production implementation's speedup.

The quality trial uses uniform negative destinations and fp32 manual training. The champion uses rank-window negatives, precision/residency choices and its production optimizer/schedule. A grouped×rank-negative comparison is already prepared in `gsv:/data/latent-basemap/sandbox/run_grouped_gate.sh`; no completed gate verdict was found at inspection. Do not queue a duplicate. Its current pass condition checks quality but **does not require the speed ratio to pass**, and it derives speed from the last progress-bar rate. Correct that before declaring adoption. Its evaluator calls default to CUDA outside the training flock; run them under the shared GPU lock or explicitly on bounded CPU resources, with failures preventing stale-score reuse.

**Follow-up C1 — cap 1–2 GPU hours after implementation.** Add actual endpoint reuse with a fixed-pair gradient check covering the production path. Benchmark ungrouped, grouped-only, and grouped+reuse with the same rank-window/int8/precision setup. Preserve pair multiplicity in the loss, fog-radius statistic and weight normalization after gathering coordinates. Use repeated timing windows and full-run elapsed time. Only the combined candidate that reaches comparable quality at least 1.25× faster earns the next scale run. At 1.42× speed, the potential saving is about 30% of elapsed time, not 42%. Test one second operating condition (larger subset or text) before making it a universal default.

## B's aggregate result survives, its cohort gate does not

All B arms train against the original full-D graph, so this is a real improvement over the earlier PCA comparison. On v1, PCA768's aggregate loss is 0.0032; on v2 it is 0.0008. Its measured training time is **856.8 versus 929.8 seconds**, a 7.85% saving. These timers exclude PCA fitting and input preprocessing. PCA384 loses 0.0072 on v2, beyond the original 0.005 aggregate tolerance.

However, both B reporting scripts calculate cohort loss as:

`min_c baseline_recall(c) − min_c candidate_recall(c)`

The registered guard is:

`max_c [baseline_recall(c) − candidate_recall(c)]`.

A good result for the lowest-scoring cohort can conceal regression in another cohort. Recomputing directly from the v1 receipt gives PCA768 losses of **0.0254 on megalith10m**, **0.0216 on synthetic-flux-klein**, and **0.0154 on diffusion-aesthetic-4k**. The recorded gate instead reports −0.0162 by comparing minima. On v1, PCA768 therefore does not pass the specified per-cohort point-estimate gate. These sample deltas are not proof of population harm.

The v2 rescore retains only each arm's aggregate and minimum score; it omits the per-source scores needed to reconstruct the correct guard. Its advertised 0.0067 worst-cohort loss is another difference of minima. A fresh per-source rescore is required before claiming v2 passes.

B also saved heads without the fitted PCA basis. Its rescore refits PCA on CUDA despite the CPU label. Reproduction of a rounded aggregate score is weaker than reproducing the transform and coordinates. Preserve the actual mean/components, normalization contract and hashes; validate reconstruction on fixed rows before relying on a restored preprocessing pipeline. A later rerun should store these artifacts from the outset.

**Follow-up B1 — cap 0.5–1 GPU hour, mostly artifact recovery/scoring.** Correct the matched-cohort calculation and report both B budgets with per-query paired differences, source-level intervals and an untouched confirmation panel. Keep PCA768 as a promising aggregate/residency candidate. If it clears the corrected guard, compare full versus PCA768 at 2M with identical original graph, storage precision and production recipe. Do not buy PCA384 or a dimension grid now. A precise larger-rung budget should follow measured production timing.

## The evaluator is a better foundation, with two remaining limits

Resealing v2 gives more observations per source, but it also changes the evaluated mixture: laion falls from 2,181/5,000 queries to 1,200/10,660. Within-v2 arm comparisons are fair; v1 and v2 micro averages are different population-weighted summaries. Report source-balanced results and a fixed population-weighted aggregate separately. Sample count alone does not establish that a 0.01 margin is resolved. Use paired per-query differences, rather than individual-score uncertainty, when measuring small losses. Retain the v1 adverse result and use untouched confirmation data instead of asserting equivalence from a changed validation sample.

The common seal excludes the **500K pilot** training rows. It does not automatically exclude large-head training. A CPU provenance join found **1,443/10,660** v2 validation queries in the 6M training set and **1,999/10,660** in the nested 12M training set. A common **8,661-query** subset remains excluded from both; the existing reference and truth can be retained for that subset. This does not invalidate the 500K pilot comparisons. It matters when scoring the 2M/6M/12M ladder.

**Follow-up E1 — evaluation before another scale rung.** Compare the existing heads on identical provenance-excluded queries, original-D truth, fixed B, and correct saved preprocessing. Report source support after filtering. The 12M run completed training during this review; its log reports own-truth v2 FFR **0.87958**, compared with 6M PCA's **0.87608**. The inspection budget doubles from 6,000 to 12,000 in that own-map comparison, so this small gain does not settle the value of another training rung. The resumed run's summary wall is 25,983 seconds; it is not an audited total including the preemption's earlier work. Its reception scorer was still in progress at inspection.

## D is not worth more GPU time yet

The tested residuals did not produce a useful local gain. That is sufficient to defer them. But the claimed halo statistic is the p99 movement over **all training rows**, not the halo subset, and cross-cohort loss is not a cross-boundary-neighbor test. The Gaussian gate is cut to zero at 3σ while its inner value is still exp(−4.5), about 0.0111: it is not the promised smooth taper. The compact run also overwrote the diffuse run's residual/JSON; only the latter's logged scalars remain. No matched whole-head anchored-update control ran.

If this branch returns later, first implement a gate continuous at its boundary, measure the actual halo and cross-boundary neighbors, save each region separately with gate geometry, and compare against an anchored whole-head update. Choose a demonstrated error region or a new cohort, not merely a dense region where the existing head already performs well. Do not spend the conditional second-stage budget now.

## Recommended next allocation

Spend roughly **3–5 GPU hours**, after CPU/code preparation: 1 hour on corrected A, 1–2 hours on fully implemented production C, and 0.5–1 hour recovering/scoring B. Use any remainder for the common excluded-query ladder comparison. These are caps, not forecasts. There is already a queued C gate; amend its prerequisites rather than duplicate it. No large automatic rollout, extra seeds or new encoder embedding pass is warranted from this tranche. C remains the best efficiency lead, B the strongest compression lead, and A deserves its first valid alternating test.
