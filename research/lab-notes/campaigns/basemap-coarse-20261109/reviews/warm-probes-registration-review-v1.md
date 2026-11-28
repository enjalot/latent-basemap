# W1 independent registration review

November 09, 2026, 12:38 AM EST. **PASS after the pre-launch dose-arithmetic clarification, under the joint A4/W1 gate.**

Scope: `registrations/warm-probes-v1.md`, its exact roster and decision 17, with previously reviewed E1/W0/A3 evidence. No code, model tensors, transform matrices, arrays or new numerical computations were inspected. Nothing in this review extends the roster beyond the six short probes.

The three recipes in both sources share E1's bound initial function, width-1024 residual architecture, trainable body/head tensors, fresh Adam state, coordinate stream, lower learning-rate schedule and 32,768 new updates. E1 is the correct unchanged-function control. Historical 4M support/650,874 updates, new 2M optimization and M1 teacher exposure are separately disclosed; comparisons with cold fits cannot isolate initialization or be described as 2M-only information controls.

The completed W0 transform and audit are bound for every arm. The affine transform is fixed and training-only, with the same frame for coordinate and pair terms; request output retains the original raw frame. Initial E1 tensor/frame identity and matched CPU256 replay on the fixed 64 calibration rows are required. This is distinct from the old CPU4096/CUDA256 tolerance failure, which remains recorded. Full-bank manifests and successful graph audits are bound for both ranking arms.

The warm MSE versus RANK comparisons retain update matching and disclose extra ranking computation. The standard-versus-one-tenth contrast is more tightly controlled: exact shared initialization, 8,192-update warmup, raw calibration records, clamped base coefficient and sampling streams. Root clarified before launch that the required equality is `lambda01 == 0.1 * lambda1` by Python multiplication after the common clamp, with no second clamp; it is not a separate quotient-equality assertion. I reread that amendment. This fixes the numerical dose precisely without promising equal final gradient ratios after the training paths diverge. Calibration and final gradient diagnostics are the declared 32 full-bank sampled batches, not exhaustive gradients.

The roster includes comparisons with E1, warm MSE, the other dose and fixed M1, preserving both sources/tiers, six budgets, panels and paired whole-family draws. Strict practical victory still requires the registered all-cell/all-primary-metric result and package ceiling. Actual bytes and CUDA latency exclude upstream encoder/PCA/runtime. Persistence, post-run control checks, protected populations and exposed-selection limitations are clear.

The 0.409878-hour fit forecast uses a larger-model proxy rather than measured warm throughput. The 3,638-second W1 maximum includes all fits and consumers and is reserved jointly with A4, giving 1.829167 new GPU-stage hours and 5.782274 paid-plus-maximum hours. Live caps, shared CPU reserve, storage guards and failure charging remain controlling. Own warm rates and complete quality readout are required before a later horizon decision.

No further scientific correction is required. Preceding claims/adoption, local commits, bound audit dependencies and the joint resource gate remain mandatory. No longer warm fit or altered recipe is admitted.

Final pre-launch roster reread: both ranking verification tasks now explicitly wait for the same-source warm MSE fit used for initial-state comparison, and each RANK01 verification additionally waits for RANK1 verification before coefficient/warmup comparison. This strengthens the declared control dependencies without changing recipe or resource scope. The PASS applies to this revised roster.
