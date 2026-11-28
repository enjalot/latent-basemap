# Candidate F4: can one global decoder retain the detail learned by windows?

**Prospective design only; no fit is admitted.** Complete R2, F3 and the remaining
S2 quality matrix first. The [independent investment critique](../reviews/next-investment-critique-v1.md)
prioritizes this comparison if native-owned ordering remains weak. Its purpose
is to determine whether routed capacity earns the seam and serving costs.
It is not a test of genuine learned multiscale sharing.

Use both existing sources, 2M training support, the frozen trunk plus canonical
FP16-roundtripped source bypass, and both 2D and 3D outputs. Reuse the original
L1 directed-edge streams, fuzzy weights, uniform negative law and all 16,384
updates per owner. No new source relationships or evaluation roles. Count
469,762,048 packed input-row occurrences per complete fit (seven slots per
positive anchor event: anchor, positive and five negatives), with the same per-owner
event hashes as L1. Every source/dimension cell must finish its horizon and
matched2M/4M quality analyses.

The local bank is the inherited sixteen-head L1 model. The proposed flat map is
`frozen_overview(x) + fixed_scale * one_MLP(normalized_features(x))`, with a zero
third overview coordinate for3D. Its coordinates do not depend on a selected
owner or any reference lookup. The frozen window radius is used only in the
training loss: divide pair coordinate differences by that event owner's radius.
Simply tying existing heads would retain an owner-dependent residual scale and
would not provide this global control.

Two fixed flat widths distinguish resource claims:

- Width128 matches one active local head:246,274 parameters in2D or246,403 in3D.
  The bank retains sixteen times that decoder capacity.
- Width1281 approximately matches the whole resident bank:3,941,639 versus
  3,940,384 parameters in2D;3,942,921 versus3,942,448 in3D. It activates roughly
  sixteen times one bank head's parameters per point. This is a storage
  comparison, not equal inference or training compute.

The candidate fixed scale is the geometric mean of the sixteen positive frozen
window radii, giving each training stream equal weight. It is computed from
training assets before any new fit. Output weights use standard deviation
`.001 * sqrt(128/width)`, with zero biases; this preserves the narrow head's
initialization law and controls the width-dependent initial variance in
expectation. Use one full3D initialization with its first two outputs for2D.
Initial residual variance remains a measured training-only descriptor, not a
quality-based adjustment. Equal owner weighting in the scale and loss does
not equalize gradient influence: owner-j loss coordinates receive residual
gain `fixed_scale / window_radius[j]`. These scale and initialization choices are part of
the recipe, not proof that all optimization differences were removed.

One global AdamW step consumes one batch from every owner, averages their
sixteen fuzzy losses, and clips the shared gradient norm at1. Use the inherited
learning rate.001, betas(.9,.999), epsilon1e-8 and weight decay.01 for16,384
global steps. This preserves event exposure and per-parameter update count;
it changes batch mixing, clipping and optimizer coupling. The bank has sixteen
independent optimizers. Neither this design nor262,144 serial shared-Adam steps
is a pure capacity intervention. Record the resulting learning curves and
gradient norms rather than concealing that qualification.

The primary descriptive contrast is flat versus L1 with retrieval restricted
to the identical owner population, using raw L1 common-frame coordinates as
the primary incumbent. Aligned L1 is secondary; native local profiles cannot
silently substitute for the exact same-coordinate restricted ranks.
It asks whether useful local ordering survives a shared pointwise function.
Global retrieval then measures the combined effect of additional competitors
and additional reachable targets; that difference is not a pure competition
effect. Retain the S1B-style same-owner recovered mass and cross-owner recovered
mass separately where saved rank arrays permit it. Inherited raw and aligned
L1 are separate references. Report all fixed/proportional budgets, coverage,
conditional recovery, zeros, inverse-mass tails, source-distance excess,
overview movement and2M-to4M density behavior. Reuse the64 frozen S3 paths to
measure actual finite motion of the global functions; do not call a structural
absence of hard routing a new continuity result. Keep2D/3D and source outcomes
separate, with paired development-family intervals and no promotion claim.

A complete registration must freeze the exact comparisons and interpretation
before any new outcomes. Measure native resumable cost prefixes for all eight
cells and forecast full training, projections, both global/restricted ranking,
uncertainty, figures and closeout. Do not admit the fits from a symbolic FLOP
estimate or shorten a horizon to fit. If the complete comparison cannot fit the
unchanged tranche envelope, retain this as a costed next experiment. A poor
result would leave shared optimization, normalization and geometry explanations
open; it would not reject global maps or learned hierarchies.
