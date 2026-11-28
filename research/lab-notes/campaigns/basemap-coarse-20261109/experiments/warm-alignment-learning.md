# W0 — fixed training-only frame alignment

Completed November 09, 2026, 12:05 AM EST.

Both 2M-A alignments and post-run audits passed. The original model tensors, package frame and canonical row provenance match exactly. Before-rotation MSE already compares centered/RMS-normalized E1 coordinates with normalized M1 labels; after-rotation MSE additionally applies the fixed orthogonal transform. That transform reduces the registered per-coordinate training MSE for each source. This is a finite training-population diagnostic, with no sampling interval or unseen-quality claim. It does not establish that coordinate gauge explains the earlier compression gap, and does not admit warm fitting.

| Source | A MSE before | A MSE after | Singular ratio | Orthogonality max | Affine witness max |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex | 0.736877380 | 0.075623627 | 0.291768754 | 4.44e-16 | 2.22e-16 |
| monet | 0.597190358 | 0.249166311 | 0.321723395 | 3.13e-16 | 1.11e-16 |

Both rotations have determinant -1, permitted prospectively. Each formula audit used eight fixed A rows and reconstructed raw z algebraically from saved CUDA coordinates; no fresh network forward or cross-backend equality was tested. The once-cast constants are persisted under the artifact target directory and are training-only. Placement is unchanged.

All four CPU tasks exited successfully; the sum of task wall durations was 12.016052 seconds. This wall-duration sum is not a CPU-core estimate. CPU use is retained in the campaign cgroup ledger; it overlaps A3 graph work and is not separately attributed here. No GPU time was used for W0. Both sources and all protected-population restrictions remain unchanged. Future quality comparisons retain all6656panels, both reference tiers and common budgets. Independent scalar claims review passed; root adopts the stated limits.
