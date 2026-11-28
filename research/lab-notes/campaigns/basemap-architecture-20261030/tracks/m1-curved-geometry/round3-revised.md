# M1 round 3 revision: bounded-feature evidence and existing-display utility

This revision addresses R3-1–R3-4 in the [frozen independent review](../../reviews/m1-curved-geometry/round3-review.md). It supersedes the corresponding interpretation, equivalence and reference-scope clauses in [round3-proposal.md](round3-proposal.md) and [round3-math.md](round3-math.md). All original artifacts remain frozen. Architecture, four primary contrasts, fits, events, horizons, precision, source information and costs are unchanged. No fit, source query, new experiment or numerical execution is added.

The retained question concerns a specific bounded residual parameterization against the same free residual architecture and unchanged producer. The map is an exactly integrable, intrinsically flat pullback whose implementation equals ordinary coordinates. It is not a test of curvature or invertibility independently of regularization and optimization.

## R3-1: distinguish the feature/head comparison from a displayed replacement

Rename D to **D_F, relative common-U feature/head finding**. Its registered display superiority/noninferiority conditions remain unchanged: the candidate common-U head must beat both the free-coordinate head and fresh U head by at least .5 percentage point in B15 point estimate, each 98.75% paired interval must have a positive lower bound, and the corresponding B250/B2000 lower bounds must exceed −1/−2 points. All heads share exactly the same eligibility, full-reference source truth and emitted-coordinate scoring. D_F is a valid comparison of these three newly fitted heads.

**D_F does not establish an improvement over the existing display.** Preserve the already budgeted **U-root** readout: take the unchanged producer's emitted FP32 root coordinates, filter its references to the same frozen U membership as the candidate head, and score in that root frame. This retains the same query/reference identities, full-reference source-top15 denominator, source/map fractional boundary ties, six budgets and C/R/1−C/C−R accounting. C must be exactly identical for U-root and the three heads. It is neither the entire unfiltered overview nor a root refit.

The existing U-root comparison is **descriptive context**, not a fifth uncorrected positive discovery. Report paired differences and intervals, broad-budget/tail behavior and all actual FP32 tie mass; do not call its favorable direction a registered replacement win. The card establishes component evidence only. A claim that the new chart improves or retains the existing same-window display requires a separately registered complete utility contrast before any confirmation run; there is no automatic allocation for it.

Replace the affected outcome decisions with:

| Qualified finding | Supported conclusion | Decision under this card |
|---|---|---|
| D_F passes; U-root is better on the same windows | The bounded features help the tested fresh heads, but their displayed result is worse than the already available filtered root | Retain the scientific component result and artifacts; do not recommend an improved displayed replacement |
| D_F passes; U-root is competitive or worse descriptively | The bounded features help the tested heads; existing-display utility is plausible but not a registered positive claim | Preserve the candidate for a prospective same-U-root utility comparison; no automatic run or deployment |
| Native routing R passes; D_F fails | Eligibility improves at comparable payload, with no relative head benefit established | Keep the scoped routing result; a display failure does not invalidate it |
| D_F passes; native routing R fails | A valid common-U feature/head result; native routing benefit absent | Keep the common-U component result; no native-composition or replacement claim |
| R and D_F pass | Two separately measured component findings | Native-router/native-head composition and same-window existing-display utility remain unconfirmed |

An unfiltered global-root threshold is not introduced. A failed same-U-root comparison limits replacement interpretation without erasing a genuine same-window feature contrast. “Retain the A product” in the original table now means retain a mathematically valid experimental named-view artifact, not establish that it improves the existing displayed view.

## R3-2: remove relative routing equivalence

Drop the routing-equivalence rule that compared an absolute-difference interval with ±10% of an estimated comparator mean. The estimated mean is not a fixed confidence margin. This card will make **no practical-equivalence claim for routing**. A non-significant or small superiority result remains unresolved, with the absolute paired interval, comparator mean, point-estimate relative difference and payload distribution all reported.

The native-routing superiority rule R is unchanged: at least 10% relative point-estimate reduction in mean exclusion versus both free and U, each paired absolute-difference interval lower bound above zero, and mean/p95 payload within ±10%. It does not assert with confidence that the relative improvement exceeds 10%. A zero-exclusion comparator cannot satisfy the practical improvement requirement; no division-by-zero convention creates a win.

Display equivalence retains its fixed margins, provided the relevant intervals lie wholly inside ±.5pp B15, ±1pp B250 and ±2pp B2000. The original outcome-table reference to practical equivalence is now restricted to **display equivalence**. It supplies no routing-equivalence inference. The four primary contrast family, 98.75% individual intervals, paired identity-family resampling, weights and fixed-fit uncertainty interpretation are unchanged.

## R3-3: state exactly what the CPU reference differentiates

The original [fixture](round3_checks.py) and [receipt](round3-checks-results.json) are unchanged. Their sixteen selected parameter-gradient comparisons all use `raw_blocks(2,3,1701,zero=init)`: two-dimensional inputs, three hidden units, seed1701, and toy biases sampled with standard deviation .02. In the `zero=True` cases V is zero but **b is not zero**. These are zero-output toy cases, not the proposal's complete d32/h128/seed42/b=0 initialization.

The separate full-shaped d32/h128 reference uses nonzero toy weights and seed2701. It checks forward values, fixed-point inversion and four outward-rounded Gram certificates. It does **not** check full-shaped parameter backward or the exact prescribed initialization. The maximum selected normalized gradient error below7.91×10⁻¹² is an author-reported finite-reference value for the toy objective, including its signed-softplus pair loss and differentiable scale penalty. The independent reviewer inspected the code but did not replay it. None of these results qualifies native tensor/device backward.

The future native gate still requires the exact prescribed d32/h128/seed42/**b=0, V=0** initialization; nonzero weights/biases; active/inactive normalization and explicit max/abs subgradients; selected parameter/input directions; hard-label signed loss; differentiable scale penalty; head/frame FP32 emission; and canonical singleton/batch/reload membership. Expected first-layer task-gradient zeros at V=0 must be distinguished from a disconnected network. All native precision and measured-cost gates remain open. No extra current reference run is necessary to repair the evidentiary scope.

## R3-4: distinguish metric symmetry from parameterization symmetry

The identity φ↦Qφ+c for constant orthogonal Q preserves JφᵀJφ and endpoint distances. It is a symmetry of those **geometric quantities**, not a claim that the proposed model class or optimizer is closed under that transformation.

Every candidate is identity plus a uniformly bounded displacement. For nonidentity Q, (Q−I)x is unbounded on R32, so postcomposing an arbitrary candidate by Q generally leaves this restricted family. The row-sum Gram normalizer also depends on the producer's coordinate axes. For H=diag(1,0), its largest absolute row sum is1; an orthogonal basis rotation through π/8 changes that bound to (1+√2)/2≈1.20710678 while leaving its spectral norm1. Padding gives the declared dimensions. The constraint can therefore impose a different shrinkage in a rotated basis even when exact singular values agree.

The producer fixes a legitimate coordinate basis. This is a basis-dependent bounded residual prior, not an intrinsic or rotation-equivariant regularizer. Equal-source, equal-initial-function comparisons remain useful in that fixed basis. No rotated-input fit or additional control is added.

## Unchanged bill and additional audit wording

The complete roster remains one exact E32 producer, two32,768-update operators and three16,384-update common-U heads; all existing routing/root-filtered readouts remain. Forecast totals remain **1.80 GPU-stage hours standalone /1.35 with exact previously funded producer reuse**, with no automatic follow-up and no addition to the48-hour portfolio. U-root was already budgeted, so R3-1 adds interpretation, not a fit or additional corpus pass. The cumulative15% diagnostic ceiling, 2GiB map-scratch ceiling, .6GiB retained-artifact ceiling and20CPU-core-hour future envelope are unchanged.

The Gram certificate must run on exact frozen effective-matrix bytes with finite operands/intermediates, faithful binary64 operations and gradual underflow. Fail closed on nonfinite inputs/intermediates. A fast-math/flush-to-zero implementation is not automatically the specified outward-rounded auditor. Certification concerns the real function of those represented weights, not rounded-forward injectivity or native tanh/autodiff.

Correct the original prose typo to: **“Upstream DINO training remains unknown. 1M new support is not a claim that all upstream information comprises1M records.”** This changes no information accounting. Actual source-neighbor utility, exposure, payload, native arithmetic, measured full-roster cost and coordinator admission remain unresolved.
