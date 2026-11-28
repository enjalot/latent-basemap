# Independent warm-frame alignment design review

November 08, 2026, 11:43 PM EST. **PASS as a prospective design supplement only. No producer, fit or launch is admitted.**

Scope: `decisions/14-warm-frame-alignment.md` and the previously reviewed warm/E1 design context. I did not inspect source coordinates, transform matrices, checkpoints, implementation or empirical alignment outcomes, and performed no numerical recomputation.

The supplement addresses a real control issue: coordinate MSE can penalize translation, isotropic scale and orthogonal orientation differences even when those transformations preserve Euclidean neighbor ranks in exact arithmetic. This is a possible nuisance here, not a demonstrated explanation of the existing results. Fitting one fixed transform using only the same 2M A rows is compatible with the allowed training population. The unchanged E1 model/request frame remains the initial-function control, and both warm arms must use the identical transform.

The proposed separation is scientifically coherent. Alignment affects training predictions and their loss frame; it does not rewrite the initial output head or request coordinates. Keeping the M1 labels fixed prevents an additional outcome-driven target choice. Permitting reflections prospectively avoids selecting an orientation using quality results. A-only singular values and residuals characterize the alignment fit; they do not establish unseen quality, identical geometries or a cause of the earlier compression gap.

The later exact registration needs these precision points:

- Define the row-vector convention and cross moment explicitly. For normalized E1 rows X and fixed normalized M1 rows Y, use C = X-transpose times Y divided by 2M if R = U V-transpose is to map X toward Y. A transposed cross moment would reverse the intended mapping. Bind row correspondence, input hashes and the original isotropic request-frame constants.
- Fix mean/RMS definitions, accumulation/reduction order, FP64 SVD policy, the numerical full-rank criterion, finite/orthogonality tolerances and failure handling before producing the transform. Rank failure must not trigger an unregistered pseudoinverse, perturbation or quality-selected orientation. Keep FP64 producer diagnostics distinct from the once-cast FP32 consumer constants.
- Bind the exact affine constants, their dtype/order and shared use by coordinate and pair terms. Declare epsilon units and gradient flow. The combined FP32 affine operation need not equal a multi-step normalization bitwise; its intended arithmetic and witnesses must be fixed without claiming arbitrary FP32 rank invariance.
- Preserve exact initial model/head/request-frame identity and matched-execution request replay. This requirement applies to the serving function; the training-only transform must not be applied a second time at inference. It does not alter E1's recorded cross-backend tolerance failure.
- Register the CPU producer, fixed A-only witness rows, dependent consumer gates, stored transform/diagnostic bindings and complete cost allowance. Exposure, protected-population restrictions, later recipe selection and launch gates remain those of the warm design and campaign.

These points belong in the later exact producer/fit card. The present note makes no empirical alignment claim and appropriately authorizes no numerical work.
