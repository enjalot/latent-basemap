# Why does the overview jump near some internal boundaries?

H46 is a bounded mechanism continuation after H44. H44's piecewise learned maps have finite internal head mismatches, but many selected paths also show overview-coordinate jumps when their nearest-anchor set changes. The native local-neighbor sets stay unchanged. Those are separate mechanisms.

Keep H44's original endpoint roster and the same65,536 root support vectors, root coordinates,15-neighbor interpolation and tree. Compute cosine distances using fixed per-query float64 reductions and stable source-ID ties. The source vectors remain the original float32 values. If an endpoint now has a different owner, keep that path unresolved. Otherwise locate the threshold with the same33-node grid and at most24 bisections.

At each bracket, evaluate the original exponential interpolation and one analytical ablation using **identical neighbors and distances**. Subtract the15th neighbor's exponential weight from every weight, then renormalize. The cutoff contribution becomes zero. Keep the original distance-width floor; if all weights vanish, use an explicitly recorded uniform fallback. No coefficient search is performed.

Evaluate both kernels at the original FP32 final brackets and at the new FP64 original-kernel brackets. Save input/root gaps, nearest14/15 overlap,15th–16th distance margins, cutoff weights, output coordinates and changed routing. A shifted threshold does not establish that precision removes seams. Tapering is evaluated as a mechanism control on these brackets, not as a validated replacement map; it can change coordinates and window ownership and does not repair disagreement between learned heads.

Qualification covers independent distance agreement, ties, singleton/reverse/reference permutation, original interpolation parity, a controlled cutoff exchange and the equal-distance fallback. The observations are finite synthetic paths with possibly shared endpoints. No continuity proof, real-arrival frequency, semantic interpolation or new quality/promotion claim is intended.

Full bounds:120 seconds CPU qualification,1,200 seconds CPU execution and120 seconds CPU analysis per dataset, **3.739 CPU-core hours, zero GPU-stage hours and0.023 GiB** including overhead. Source/PCA reads and failures count; all numerical work remains within the existing36-hour clock.
