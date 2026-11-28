# Card057: confined collapsed-output repair — CPU design, not GPU admission

2026-09-13. Root owns this follow-up under the extended owner research window.
Current GPU sequence052→053→054 is unchanged. This document is a design
record; freeze a complete data/scoring/throughput protocol before GPU release.

## Motivation

The complete census shows44,416 all-final-inactive rows in ordinary2M and22,477
in half4M, including training rows. Earlier12M2D work showed useful information
can survive before the final activation, but a learned correction readout
failed its fidelity/latency screen. Test a small inference operator restricted
to the identified defect, with healthy outputs copied exactly.

## Implemented operator

For final preactivation z, let m=max(0,−max(z)), g=m/(m+1). Only rows with
max(z)<=0 receive an offset. Start with1e−4*g*W_out*z (no output bias), and
cap the FP64-composed offset norm at0.001R. Every active row is copied from
teacher FP32 output, with no extra addition. The gate vanishes at the ReLU
boundary. The slope is a heuristic transferred from039, not an optimized or
literature-prescribed value. The gate uses native preactivation units.

Synthetic CPU controls pass independent scalar calculations, unchanged active
outputs, zero-boundary identity, exposed offsets and clipping, per-row norm
matching under direction permutation, and nonfinite rejection. This validates
operator arithmetic only, not a scientific effect or GPU execution.

## Intended diagnostic

Use ordinary2M and half4M; freeze each original model and a teacher-only RMS
radius from a predeclared reference. Select targeted nontraining collapsed
queries outside the chosen reference and previous explicitly listed evaluation
queries. Label the population precisely; do not claim whole-program novelty
merely because queries are new to this one scorer. Keep an existing general
panel as a guard. No source-balanced population claim from targeted sampling.

Compare teacher, proposed repair, and matched-norm shuffled directions. The
latter is a finite-panel diagnostic, not a deployable input-to-map function.
Reference and query controls must be shuffled separately, with persisted
permutations, so query outputs cannot influence reference perturbations.
Require enough nonzero direction donors and report unchanged/degenerate cases.
Use each path's own complete reference coordinates for scoring; changing only
query coordinates would answer a different question.

Primary quality must use actual device FP32 persisted output and exact/tie-aware
retrieval, with both teacher and shuffled-control comparisons. FP64 composition
alone cannot certify FP32 movement or neighbor order. Report realized movement
after rounding, exact-duplicate counts and representational erasure. Select
practical benefit/retention margins before outcomes. A reduced pile count alone
is insufficient evidence of useful separation.

## Remaining before admission

Build and freeze ID/reference/support manifests, radius, sampling exclusions
and all gates; preserve controls and score hashes; implement real-device
forward/precision and throughput controls; prove the original frozen head
matches stored teacher coordinates under the established tolerance; verify
healthy output identity in device FP32; measure end-to-end input/projection/
copy costs with one backbone and the actual correction. Include all prep,
failed attempts and evaluation occupancy in the future card/window ledger.
No GPU job or source modification to any active training runtime by this draft.

## 2026-09-13 01:06 UTC — development panel frozen

card057-panel/manifest.json now fixes512 targeted queries per head and the same250K reference. Both training draws, the enumerated032/048 evaluation panels, both fullcloud support tiers, and reviewed census thumbnail samples are excluded; selected encoder hashes are unique within each head. These are development queries selected using an exposed teacher defect, not fresh whole-program confirmation. Teacher-only centered RMS radii are13.064405657587177 (ordinary2M) and10.011524755676186 (half4M). Independent46-check identity/exclusion/radius auditPASS. No repaired output or quality score was computed. Prospective gates, real-device/precision/cost canaries and runtime release still remain.
