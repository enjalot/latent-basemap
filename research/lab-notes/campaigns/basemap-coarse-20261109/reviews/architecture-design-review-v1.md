# Independent architecture design review

Reviewed November 08, 2026, 09:04 PM EST. Scope: only [09-architecture-design.md](../decisions/09-architecture-design.md). No code, models, coordinates, numerical artifacts or P2 outcomes were inspected or recomputed. The teacher-body description and parameter counts are root-provided design metadata, not independently verified by this review.

**PASS as a prospective design; no exact roster or GPU work is admitted.** Complete P2 evidence, a documented reason for the follow-up, input/cost bindings and separate registration/adoption remain required. This disposition does not endorse the page's provisional characterization of partial P2 outcomes.

The proposed contrast is useful and bounded: four fresh residual MSE probes versus their corresponding shallow P1 MSE controls, at the same 32,768-update horizon, direct support, target frame and package size. Both sizes and both sources prevent a favorable isolated cell from defining the result. Holding the coordinate objective fixed separates this comparison from changes to neighborhood supervision. Architecture, depth, activation and initialization shape change together; the page correctly avoids a pure-depth or residual-connection causal claim. Matching parameter/package size and update count does not match FLOPs, runtime or optimization difficulty, so those measured costs must remain visible.

The final registration should fix the following before any residual outcome:

1. Exact residual-block equations, activation placement, biases, any branch scaling and initialization rule. “Additive linear/ReLU residual blocks” admits several different computations. Bind the final widths and full package contents; parameter counts alone do not establish the 1% package match. Post-fit verification can confirm the root-provided counts and match. Any mismatch must be reported and resolved prospectively rather than silently retuned using quality outcomes.
2. The exact shallow P1 comparators, paired residual-minus-shallow and residual-minus-fixed-M1 contrasts, inherited bootstrap draws, all six budgets and serving protocol. Retain the strict practical win and pointwise exposed-selection qualifications; an improvement over a weak short control is not itself recovery of the M1 gap.
3. The measured-cost rule and remaining reserves before any longer residual fits. A longer fresh horizon stretches the cosine schedule and is a new training recipe. No result from these four probes automatically admits longer training, a new loss, warm starts or a changed graph.

The existing 14.2 MB global option is correctly retained as a practical comparator. Exposure language should distinguish a fresh student with 2M direct supervision **and inherited 4M teacher exposure** from a warm-started checkpoint that itself received 4M training. Calling the fresh student simply “2M-only” would conceal the common distillation exposure.

The stated limits prevent a failed shallow recipe from becoming an impossibility claim about compression. Any adaptive choice should address the full reviewed uncertainty and preserve the campaign's remaining routing/consumer work and hard resource caps. The useful-fitting target does not authorize an unchanged repeat or force an architecture launch.

No job, commit or push was performed by this reviewer.
