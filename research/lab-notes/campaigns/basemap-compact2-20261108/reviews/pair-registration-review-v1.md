# Independent Compact2 teacher-pair registration review

Initially reviewed 2026-11-07 09:26 EST; A1 rereview completed 09:29 EST. **Final decision: PASS for A-only preparation. A1 resolves the precision requests. Calibration and continuations are not admitted by this review.**

Scope: `registrations/pair-v1.md` and inherited, previously reviewed ladder definitions. No implementation, current ladder outcomes, arrays, fits or outcome calculations were inspected.

Initial precision requests, resolved by A1:

1. Explicitly exclude every row sharing the anchor's stable ID from its positive-neighbor set, rather than only the anchor row. Define the final tie breaker after distance and stable ID if duplicate IDs exist. State whether the fifteen entries are eligible rows or unique IDs, and preserve the registered population rather than silently dropping an anchor with insufficient eligible neighbors.
2. Specify ordering within each parent list used by PCG64 negative draws, for example original A row position. “Parent-sorted A row list” alone leaves the ordering of equal-parent rows unspecified. Together with the tie rule, this makes the prospective cached identities reproducible rather than fixing only their distribution.
3. Replace the claim that both losses therefore begin at comparable gradient strength with a conditional statement. Lambda clipping and zero-gradient cases can prevent comparable strength. Publish clipping/bound hits and achieved `lambda * g_pair` relative to `g_coordinate` on the calibration batches, retaining defined zero/undefined cases. This changes reporting of the prescribed calibration policy, not its coefficients or rule.

The objective is a genuine pair intervention. It matches teacher log ratios of positive/negative squared distances; it does not merely reweight pointwise coordinate errors. The ordinary coordinate term supplies frame information that relative distances cannot identify. Original-parent pair construction, possible cross-child positive pairs, and fixed global evaluation teacher targets are explicitly distinguished. A-only graph preparation depends on fixed targets, not fitted-cell selection or evaluation truth, so it may precede ladder completion once the two identity/order definitions are fixed.

The radius floor and epsilon are prospectively defined, including parents with no positive radii. Zero-radius anchors remain represented. Uniform parent-local negatives exclude all declared positive identities and the anchor identity. The repeated negative cache does not change evaluation eligibility or create a request-time lookup. The loss remains a teacher-relative geometry hypothesis; it does not establish source-neighbor preservation unless the registered source-recovery metrics improve.

The continuation control is appropriate: identical selected starting checkpoint, full update count, fresh optimizer, learning-rate schedule, coordinate term and coarse-task rule. Both arms are compared to the selected start, preserving visibility of damage from continuation itself. PAIR_CONT has extra endpoint gradient work, so “matched” means matched starting state and anchor updates, not equal FLOPs, endpoint exposure or runtime. Any gain belongs to that intervention package and does not isolate a compute-independent superiority of the loss.

Source-specific lambda follows one prospectively defined A-only gradient calibration policy with no optimizer updates or development tuning. Its result must be bound before either arm starts, along with the selected checkpoints. The four-cell joint lower-bound criterion, full six-budget profiles and partial/unresolved reporting are appropriate for conditional exposed-development inference; they are not confirmation or seed robustness.

Only A-only preparation can be authorized after the precision amendment. Calibration and the two-source continuations must still wait for the complete ladder, the common selected configuration and exact checkpoint bindings, a measured forecast covering both controls/treatments plus consumers/verification, and independent admission review. The hard total ceilings take precedence over the useful-fitting-hour target. This review supplies no numerical runtime forecast and permits no outcome-based coefficient revision.

## A1 disposition

Reread the added A1 text only. Every same-stable-ID row is excluded from positive construction; eligible teacher-label rows have distance/ID/A-row ordering, with original A-row order for parent lists. PCG64 traversal and rejection order are now explicit. The required 2M-by-15 row-label artifact and retained population do not permit silently dropping an anchor if its required entries cannot be produced. Duplicate-ID counts are reported.

The calibration statement is now qualified, with bound-hit flags, all norms and achieved gradient-strength ratios retaining zero-denominator cases. This resolves the reporting claim without changing lambda selection. A-only preparation may proceed. The later checkpoint, calibration, forecast and admission gates remain unchanged.
