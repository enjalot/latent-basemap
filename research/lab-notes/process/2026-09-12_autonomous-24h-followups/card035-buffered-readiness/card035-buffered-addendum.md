# Card035 pre-output engineering addendum — 2026-09-12 22:50 UTC

The original projection helper retains the same strict FP32 arithmetic and 256-row model batches. A separate BufferedProjector holds small output/count tensors on device until each head finishes a 32768-row chunk, then validates and copies them in bulk. The original helper and every other frozen runtime remain unchanged.

Before retry outputs, compare both helpers on the first32768 pre-existing reference IDs for all four heads. Every coordinate and final-positive count must be bitwise equal, including three alternating timing repetitions. Select buffered only when its median elapsed time is at least10% lower; otherwise use the original helper. This is a hardware-execution selection, with no quality outcomes, changed model/rows/normalization/batch/precision/tolerance/gates. It does not assume equivalent results across different GEMM batch sizes.

All CPU boundary cases and an exact all-inactive control must pass before release. Existing GPU FP64 fidelity, hook invisibility, genuine interrupted stream, identity rejection, resource and measured-whole-workload admission remain mandatory. Preparation is charged to Card035's unchanged2400s total cap and the original autonomous deadline. No extra budget.
