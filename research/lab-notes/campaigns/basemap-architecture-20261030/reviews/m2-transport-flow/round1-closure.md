# M2 round-one revision closure

**Recommendation: test the minimal form, subject to the stated future execution and cost qualifications. R1–R7 are closed as design objections.** The revision makes the required changes rather than merely accepting the review labels. It does not close any empirical question about hard-router quality, optimization, unseen geometry, or useful population scale. The ODE remains outside both proposed cards.

Reviewed revision: [round1-revised.md](../../tracks/m2-transport-flow/round1-revised.md), SHA-256 `c54c3fe223e90fce973512b69553bf33b789ec27012881fab8e6fc67717f92e2`, together with [round1-response.md](../../tracks/m2-transport-flow/round1-response.md), [revision manifest](../../tracks/m2-transport-flow/round1-revision-manifest.json), and the new synthetic script/results. This closure follows [R1–R7 in the independent review](round1-review.md).

## Preservation and verification

An independent hash pass verified every original artifact against its frozen round-one manifest: proposal, math, sources, original script, and original results are unchanged. All four revision hashes match their revision manifest. The original independent review and its two check artifacts also retain their frozen hashes. Full values are in [closure check results](round1-closure-check-results.json).

I inspected the new script and results without running a script that would overwrite the researcher's frozen outputs. I independently checked the revised cost-scaled exact-router formula, one entropic proximal step, 2D/3D mask indexing, chosen-kernel clamp radius, event counts, and map-tie budget arithmetic in [round1-closure-checks.py](round1-closure-checks.py). This used standard-library scalar arithmetic, one thread, nice 19, empty CUDA visibility and a 256 MiB address-space limit; `/proc` peak resident memory was about 16.1 MiB. No model/corpus arrays, protected outcomes, graph construction, GPU, or queue were used.

Read-only runtime source inspection independently confirms the graph suffixes, saved H0 tree state, parent fit receipt conventions, the 1,024 calibration-query role, availability of calibration in the clean-reference truth roster, and the inherited fractional map-tie scorer. This verifies the proposed binding method, not the contents or availability of the numeric artifacts. Receipt/hash validation remains future preflight work.

## Closure by objection

| ID | Actual revision evidence | Design disposition | Future gate that remains |
| --- | --- | --- | --- |
| **R1: missing exact graph-free baseline** | Revised lines 50–67 normalize costs by `t_C`, derive `W_c=2μ_c/(εt_C)` and `b_c=−||μ_c||²/(εt_C)+log v_c`, make R2-exact mandatory, export 272 FP32 values, and distinguish probability tolerance from owner/overlap parity near ties. R2-distilled receives zero fits in the minimal card. | **Closed.** The unnecessary approximation is removed from the principal baseline. My independent test with non-unit `t_C` matches within `2.22e-16`. | Actual target-table convergence, FP32 export tolerance, hard-decision margins and serialized batch/order/reload behavior. Exact extension still does not guarantee unseen hard balance. |
| **R2: native/neural overview confusion** | Lines 9–32 explicitly correct the original attribution, use H0 neural coverage 79.60%/91.16% at clean1M, retain H1 as separate native-insertion context, reuse the saved H0 tree, and disclose its 16,384 alignment-fit inputs. The failed large-width A1M checkpoint is no longer presented as the parent being repaired. | **Closed.** The relevant stronger baseline and its information are now visible. | Resolve the named A4M fit receipts and H0 artifact hashes, reproduce H0 identities/owners, and verify the selected projection arithmetic before comparison. |
| **R3: hard-router qualification** | Lines 73–95 specify one ε, three bounded training-only λ values, at most one selected teacher/student, hard occupancy and margin gates, weighted cut improvement, owner/edge disagreement limits, and served-student calibration against both R2-exact and H0 at bounded loading. Distinct solver, soft-to-hard, amortization, loading and compute failure labels are explicit. | **Closed as a design request.** The soft surrogate is no longer an admission proxy. The thresholds are deliberately restrictive and are labeled as limits of this tested recipe. | Whether any teacher passes, whether the student reproduces it, and whether calibration/development improvements hold. A rejected setting does not reject all graph-informed routing. A teacher score is not an unseen result. |
| **R4: graph, solver and fitting recipe** | Lines 20–32 bind the exact A1M assets; lines 69–79 distinguish qualified approximate source graphs from exact row identity and specify symmetry, isolates, normalization and stopping. Lines 99–107 define weighted positive sampling, nine uniform within-chart negatives, counter-based replay, the actual UMAP kernel, negative weight, movement term and optimizer. | **Closed at specification level.** Read-only `main_fits.graph_dir` confirms OpenAlex's unsuffixed A1M graph and MONET's `-v3` graph. The graph writers and H0 exporter match the stated receipt/state scheme. | Real artifact verification, source/row consistency, solver numerical qualification, replayed-pair parity, loss/gradient checks and actual exposure. The new sampler is explicitly a different recipe from the inherited adaptive sampler. Apply the map-tie clarification below at implementation. |
| **R5: compulsory 2×2 dependency and estimand** | Lines 5, 95, 99 and 111 fix the compulsory head pair to H0 regardless of R3 success. Lines 109 and 146 label cross-router comparisons as complete-recipe interactions and defer the second pair to a qualified, budgeted extension. | **Closed.** The head question has its own valid substrate and can survive a routing failure. | Matched pair streams, losses, membership, successful-update schedules and reporting must hold in the implemented H0 pair. The test does not identify the causal value of a newly trained high-D trunk. |
| **R6: unbounded roster/cost and scale** | Lines 123–148 choose OpenAlex in advance, list exactly two scored heads, remove optional head/ODE fits, count events and discarded pilots, give a measured forecast formula, reserve a routing cap, and define full-pair/short-prefix/no-pair decisions before scores. K=16 at 100M is explicitly about 6.25M rows per balanced chart. | **Closed as a budgeted design.** The narrowed card is discriminating. Its two full heads total 131,072 updates, 134,217,728 positive and 1,207,959,552 negative events; the quoted 27.5 ms/update head allowance is arithmetically correct. | Actual end-to-end throughput, memory, disk and scoring costs. The pilot may legitimately select only the fixed 16,384-step prefix or no geometry fit. The 2.5 h and conditional 5.5 h remain portfolio requests, not allocations. |
| **R7: identity, masks and collision escape** | Lines 36–44 explicitly put all retained `h` features in the first display condition block, reverse masks with writeback, fix normalization and initialization, and disclose zero initial gradients in other blocks. Lines 113–119 restrict collision language to expressivity and prohibit silent jitter. | **Closed.** Both mask partitions are valid; the chosen kernel's flat pair-distance radius is independently reproduced as `2.46267e-5`. No collision-removal training claim remains. | Validate the actual network's initial coordinates and gradients, including float normalization round trips. Other noncollapsed pairs may or may not supply useful gradients. A later perturbation intervention needs a separate matched comparison. |

## New solver mathematics is consistent, with limited verification

The proposed update is an entropic proximal-gradient step for `f=nF`. With smooth gradient

\[
G=C+(n\lambda/S)LQ_t,
\]

the subproblem is

\[
\min_{Q\in U}\langle G,Q\rangle+\epsilon\sum Q(\log Q-1)
      +\eta^{-1}D_{KL}(Q\|Q_t).
\]

Its unconstrained log kernel is precisely `(log Q_t−ηG)/(1+ηε)`; row/column KL projection imposes the required marginals. The degree bound `λ_max(L)<=2d_max` also supports the conservative proposed step scale. The double-centering stationarity residual removes the additive row/column multiplier space correctly.

On a tiny four-row example containing an isolated node, the independent proximal-step KKT residual is `2.22e-16`, row residual `1.11e-16`, and column residual zero. This checks the update's formula and normalization. **It does not qualify 200 outer iterations, three million-row teachers, the stopping tolerances, or the wall-time forecast.** Those remain explicit future solver/compute gates. No further algorithmic change is needed just to close the original objection.

The hard-routing thresholds are not derived guarantees of usefulness. For example, requiring every chart's owner fraction in `[1/(4K),2/K]` and 90% of probability margins above .05 can reject a coherent but uneven partition. That is acceptable here because the revision declares a constrained recipe and preserves a separate H0 head test. Any broader router study must treat a gate failure accordingly, rather than interpreting it as a family-wide negative.

## One metric wording issue to resolve in execution registration

Revised line 152 says to use the “actual returned B after map ties.” That phrase is ambiguous and must not be implemented as admitting the entire boundary tie group at full credit. The existing scorer's contract remains authoritative:

\[
B_{\rm actual}=\min(B_{\rm requested},|V_q|),\qquad
\operatorname{credit}(j)=\operatorname{clip}\big((B_{\rm actual}-g_j)/t_j,0,1\big),
\]

where `g_j` counts strictly closer eligible references and `t_j` counts the exact-distance tie group. Fractional requests use the full reference population after applicable self exclusion, with the registered rounding; they are then clipped to the eligible view. A boundary tie does not inflate B. For B=15, ten strictly closer records and ten tied records, each tied record receives .5 credit, for effective candidate mass 15 rather than 20. Raw tie-group size can be reported separately.

I checked this against `benchmark_20261019/metrics.py`'s budget clipping and fractional-credit implementation. The source-truth weights there sum to 15, so the revision's `C` and `R` division by 15 is consistent. **Bind the unchanged scorer and include the tiny tie fixture in future qualification.** This is a narrow implementation clarification, not a request for another architecture round or an added empirical arm. It does not reopen R1–R7 or make the repaired minimal comparison uninformative.

## What the bounded card can establish

The minimal geometry experiment can establish whether these six finite couplings improve the specified unseen chart metrics over this same-input residual head under a fixed, correctly inherited H0 partition, source graph and new pair-sampling recipe. The unchanged restricted overview separates changed coordinates from candidate restriction. A positive result would be evidence about this finite parameterization/optimization intervention; it would not demonstrate a special benefit of invertibility, better global F coordinates, or useful 100M chart resolution.

The routing experiment can establish whether the specified graph correction survives its hardening/distillation gates and improves source-neighbor eligibility at the declared loading relative to both the exact graph-free classifier and neural H0. The graph teacher uses training information; the student is what serves. The separate calibration and already exposed development roles do not become independent confirmation.

The primary comparison should remain the two H0 heads plus routing-only evaluations. There is no need to restore the removed affine, spline, 2D-only, fresh-trunk or ODE fits to achieve round-one closure. Their absence narrows interpretation: even a coupling win cannot identify which architectural feature caused it. A precise residual tie or win is useful negative evidence at the tested horizon, while inadequate eligible-row exposure, numerical failure or a cost-limited prefix keeps the broader hypothesis unresolved.

**Coordinator handoff:** all seven original design requests are repaired in the frozen revision; originals are preserved. Carry the map-tie wording clarification into the execution manifest. The minimal OpenAlex card is now a coherent candidate for at most 2.5 of the portfolio's 48 GPU-stage hours, only after admission by its measured pilot. The empirical gates, dense-population question, replication and complete serving utility remain open; continuous flows have not earned a budget through this closure.
