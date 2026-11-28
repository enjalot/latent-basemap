# W0 independent registration review

November 09, 2026, 12:03 AM EST. **Initial disposition: two narrow precision amendments required before CPU admission.**

Scope: `registrations/warm-alignment-v1.md`, `warm-alignment-roster-v1.json` and `decisions/16-warm-alignment-preparation.md`. I reviewed registration text and provenance/resource metadata only. No implementation, model, matrix, coordinate array or empirical alignment result was inspected or recomputed.

The A-only inputs and correspondence are bound for both sources, including E1's CUDA training realization, original model/package, M1 normalized labels and canonical training provenance. The prescribed row convention C = X-transpose times Y and R = U V-transpose is consistent. Mean/RMS reduction order, unpadded blocks, full-rank ratio threshold, reflection policy, orthogonality criterion, fixed constants and once-only FP32 casts are explicit. The request function is unchanged, no evaluation input enters alignment, and inherited initialization/teacher exposure remains disclosed.

Before execution, clarify two details:

1. Define the reported before/after MSE formulas and reductions explicitly, including the row/dimension denominator. The current text does not distinguish mean squared Euclidean residual per row from mean squared residual per coordinate. Fix the same accumulation policy for both diagnostics before their values are observed.
2. Define the formula-witness raw vector z explicitly. For the intended algebraic witness, derive z = (Q - m0) / s0 in FP64 from the saved request-space row Q, requiring a finite positive scalar s0, and compare the registered FP64 affine expression with ((Q - mu) / r) times R. Using a newly evaluated CPU network output instead could compare a different numerical realization with saved CUDA Q, contrary to the stated formula-only scope and 1e-12 tolerance. This is a specification clarification, not a claim about unseen implementation.

The remaining claim limits and gates are sound. Alignment residuals, singular values and determinant are finite A-population diagnostics, not unseen quality, target selection or proof of a gauge explanation. The later consumer must bind the realized manifest and depend on its completed audit. Any future warm fit still requires its own matched-execution initial request replay, recipe, cost forecast and review; W0 admits none of those fits.

The exact roster contains only four CPU producer/audit tasks, bounded at 300 seconds each with single-thread libraries, for a 1,200 CPU-core-second reserve and zero GPU admission. Root adoption and a local registration commit precede execution. Live resource/storage limits, protected populations and charged failure handling remain controlling. No other scientific amendment is required.

## Final disposition after pre-execution amendments

November 09, 2026, 12:04 AM EST. **PASS for the exact CPU-only W0 registration.** I reread the amended card. Both MSE diagnostics now use explicit squared-element sums over ascending 65,536-row FP64 blocks, sequential block-total addition and a single division by 3 times 2M. The fixed-row witness now derives z from saved Q in FP64 with finite positive scalar s0, compares the two stated FP64 expressions and explicitly performs no network forward. These changes resolve both ambiguities before W0 outcomes. The unchanged roster remains appropriate. Root adoption, the local registration commit and live CPU/storage gates still precede execution; no warm fit, recipe or GPU work is admitted.
