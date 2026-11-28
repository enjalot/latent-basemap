# C1 and C2 registration

Frozen before new outcomes. Input identities are in inputs-v1.json. Scientific scope is fixed here; implementation repairs may be logged without changing the recipe. No outcome-based arm selection or coefficient/seed sweep.

## Common population and outputs

Each dataset has 2M A training rows and the exact inherited query pack: development [0,4096), fitted-A [4096,4608), fitted-B [4608,5120), fitted-C [5120,5632), calibration [5632,6656). All roles remain separate. Source truth is inherited clean 2M/4M truth, full fractional mass 15. Candidate budgets are 15, 250, 2000, half-up 0.01%, 0.1%, 1% of references, clipped to eligible candidates. Stable-ID self exclusion and fractional rank ties are retained. Fixed fine-child, sibling-under-parent, outside-parent categories always use original ownership, including in learned-routing results.

Report both levels (16/64), global and owned views, both reference tiers, both datasets for every arm. Global is primary. Owned C2 uses each arm's actual route; eligibility changes are explicit. All profile and direct treatment-minus-control contrasts are reported without filtering by significance. Show all six source-recovery budgets, teacher-top15 retention at all six candidate budgets, zero B15 recovery, coverage, inverse90 tails, same-child/sibling/outside-parent mass, coordinate error and error/radius diagnostics. Teacher retention uses the fixed teacher's deterministic distance-then-stable-ID nearest 15 as targets; student candidate ties receive fractional credit. It is distinct from true source recovery.

Primary inference: 4,096 development families, sorted inherited family order, 8,192 draws with PCG64 seed 20261166 (OpenAlex), 20261167 (MONET), percentile indices 204/7987. Report paired point estimates and pointwise intervals. Other panels and support strata are descriptive; no pooling them into confirmation. Radius-zero cases are retained, with positive error / zero radius infinite in diagnostics.

## C1: neighborhood-scale coordinate objective

Two fresh CHILD_SHARED128 students per dataset, exactly the F5Y architecture (1,860,256 parameters), seed 42 core and 142 tokens, 32,768 updates alternating coarse/fine, 16 parents x 256 rows per update, identical saved events. Adam, cosine LR .001 to .00001, clipping norm 5, original pooled parent normalization. All 2M A query-like labels retain stable-ID exclusion. The dense coarse/fine teachers, frames, route and student capacity are unchanged.

MSE control uses original coordinate MSE. SCALE changes only fine updates: per-row loss is `(0.1 + 0.9*w_i) * mean((prediction_i-target_i)^2)`. `r_i` is distance to the 15th other A fine-teacher label in the *global displayed map*. Compute using all 2M A labels, excluding self. For parent p, epsilon is the first percentile (NumPy linear quantile) of positive r within p; if no positive r, epsilon=1. `u_i=1/max(r_i,epsilon_p)^2`; `w_i=u_i/mean_A_in_parent(u)`. Thus each parent has mean loss weight one, zero radii remain included, and 10% ordinary coordinate loss anchors the frame. Coarse updates remain ordinary MSE. This tests local-density weighting of coordinate approximation, not explicit pair ranking; a negative result does not reject all neighborhood objectives.

Keep event count and all network work fixed; the scalar multiplication is the only added fit work. Persist model.pt, head tensors, frames, all 2M training coordinates, all 4M reference coordinates and all query coordinates for both levels. Retain radius and weight arrays, loss/clip traces and actual event hashes. Reused F5Y results are context, not a substitute for this matched control.

Claim rule: support for this objective requires positive paired changes in both teacher retention at B15 and true B15 in each dataset/tier (all four global fine cells); report point and interval direction separately. Broad losses and tails remain visible. Partial or unresolved changes are not general success. Persistent large copying error leaves capacity/optimization open.

## C2: design pass and frozen routing comparison

Choose fixed versus learned routing; do not also change parent sharing. Useful target remains the dense native teachers, frozen prospectively. The coordinate model is always the C1 MSE child student, selected now regardless of C1 outcomes. Freeze its heads and frames. This isolates replacing the routing function and removes the hidden source lookup from a request.

Learn a single 768 -> 256 GELU -> 256 GELU -> 64-logit classifier per dataset, seed 43. Inputs are canonical A embeddings; labels are frozen original child IDs for all 2M A rows. Parent is floor(argmax/4); child token is argmax%4. Train 16,384 updates, batch 4096, Adam .001 -> .00001 cosine, gradient clip 5; use the first 16,384 original C1 event batches flattened to preserve balanced parent exposure. Loss is unweighted cross entropy. No calibration/dev labels, no oracle router correction, no joint head tuning. Distinct training cost and routing parameter increase are reported.

Compare FIXED (C1 MSE with original root lookup) against LEARNED (same exact heads with classifier). Persist classifier model.pt and all projected routes/coordinates. Report coarse/fine route agreement by panel, confusion, quality conditional descriptively on correct/wrong route, global detail and actual owned coverage. A smaller payload alone establishes dependency reduction, not adequate detail.

Request contract: canonical 768-float embedding in, 2D coordinate and route out at level16/64. Learned package must contain only classifier, heads and frames; it must run in a fresh process without reading source, teacher, query or reference files. Record actual opened data files, union of required bytes, weight bytes, runtime RSS/device allocation, cold load and warm latency. Report caller embedding/PCA preprocessing separately. Compare loaded fixed/learned singleton and batch64 on the same 64 calibration rows, three warmups and five alternating paired passes; count source routing in FIXED. Verify batch/reverse/duplicate stability with numerical tolerance and report any non-exactness. Lookup-free learned routing can still make discontinuous decisions.

No C2 claim of scientific utility follows from serving equality. Report direct quality contrasts and intervals in all cells. Frozen C1 control is reused once, with cost charged once.
