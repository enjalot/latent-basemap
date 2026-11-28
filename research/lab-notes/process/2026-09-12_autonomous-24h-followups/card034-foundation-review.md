# Card034 foundation review — blocking repairs before calibration/admission

Root reviewed e1c5aa5 while the runner continues CPU implementation. This does not change the scientific protocol or release GPU work.

1. `phi_from_emb` currently uses unguarded `d2**B`. At exact zero and B<1 the backward is singular; under AMP the subtraction/square may also executeFP16. Reuse the existing verified radial contract from card024-code core `_low_dim_qs`: FP32 deltas/r2; `radial_nz=r2.clamp_min(finfo.tiny).pow(B)`, `radial=where(r2==0,0,radial_nz)`. Preserve exact zero forward and zero finite gradient, finite nonzero near/far gradients. Reject nonfinite inputs/losses; do not conceal them with `nan_to_num`.

2. NCE and InfoNCE currently take `log(_clamp(phi))`, importing UMAP's1e-7 probability floor into both new objectives. The protocol preserves that probability clamp ONLY for grouped_umap. NCE and InfoNCE need stable UNCLIPPED `logphi=-log1p(A*radial)` (as024's verified contrastive helper). This matters when learned-normalizer coordinates expand; clipping would erase the distant-positive gradient and alter the comparison. Design the shared API around guarded radial/logphi, with the UMAP probability clamp applied only in its branch. Freeze calibration only after this repair.

3. Extend actual production-helper CPU checks with exact-zero/near-zero/distance1e5 and rejection of NaN/Inf. Independent scalar losses AND finite-difference head/tail gradients for all three objectives; verify NCE/InfoNCE far-tail gradients are nonzero (not a clamped plateau). Shared-head versus repeated-head accumulated gradients should hold for each objective, not just InfoNCE. Current random moderate-distance checks cannot detect issues1/2.

4. Strengthen the short-tail canary to assert row counts4,4,2 across a10-edge epoch, exact positive/noise counts and no duplicated/skipped positive edge within the permutation, not only that every output has10columns. Constructor/state validation must reject empty graph, n<2, invalid endpoint IDs and malformed permutation/cursor before any resampling loop or resume.

Continue all remaining trainer/calibration/validator/canary/preflight/chain work without waiting for another ACK. No current033or035file edits and noGPUlaunch.
