# W0 independent scalar claims review

November 09, 2026, 12:05 AM EST. **PASS.**

Scope: `experiments/warm-alignment-learning.md`, `reviews/warm-alignment-scalar-evidence-v1.json` and the final W0 registration. Only saved scalar diagnostics, artifact bindings and manager-supplied verification/accounting metadata were read. No matrices, model tensors, coordinates, implementation or new numerical computations were inspected or performed.

The table agrees with the packet. OpenAlex registered per-coordinate A MSE falls from 0.736877380 to 0.075623627; MONET falls from 0.597190358 to 0.249166311. In these registered diagnostics, "before" already uses centered, RMS-normalized E1 coordinates and normalized M1 labels; "after" additionally applies the fitted orthogonal transform. These are not raw request-space errors or estimates of unseen reconstruction quality.

The saved singular ratios, 0.291768754 and 0.321723395, satisfy the preregistered full-rank criterion. Orthogonality errors and the eight-row affine witness errors are below their respective registered thresholds. Both determinants are -1, which was explicitly permitted before outcomes. The packet reports exact source package state, frame and canonical-row provenance, and 2M unique training IDs for each source. Those are root-owned verification assertions, not independent numerical certification.

The report correctly describes the witness as algebraic reconstruction of z from saved CUDA coordinates, with no fresh forward or cross-backend equality test. It does not reinterpret E1's historical tolerance failure. The training-only constants leave placement unchanged and do not imply that gauge differences explain the earlier compression gap, that the geometries coincide, or that warm fitting will improve quality. No sampling interval or new evaluation metric is claimed.

All four supplied task receipts show successful completion and zero GPU-stage time. The reported 12.016052-second sum is explicitly a sum of task wall durations; it is neither exclusive campaign elapsed time nor CPU-core attribution. The report appropriately leaves CPU accounting in the shared cgroup ledger because W0 overlapped A3. No resource or quality claim exceeds the supplied metadata.

No scientific correction is required. This review admits no warm recipe, producer beyond completed W0, or fit; future consumers still require the realized manifest binding, completed audit dependency and separately reviewed admission.
