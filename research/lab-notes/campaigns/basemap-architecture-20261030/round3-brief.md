# Third round: connect the architecture to useful windows

**Assigned October 30, 2026; research only.** The eight-hour session ends at 10:40:17 UTC. Submit this round's frozen proposal by approximately 07:00 UTC so an independent review, response and closure can finish before synthesis. Begin after your round-two revision is frozen; its reviewer can close it in parallel. No GPU, corpus loading, new graph, queue or runtime mutation is authorized.

The first two rounds established sixteen distinct proposals. This round asks which connections between their mechanisms answer the owner's central question: can computation inside the network learn a better coarse representation, use it to select stable windows, and preserve more useful detail at a given total model and serving cost? A connection is a hypothesis, not an already validated package. Read the now-frozen proposals named below, their available reviews, and the common contracts. Do not read another researcher's developing third-round work or your reviewer's developing review.

## Independent assignments

| Track | Third-round direction | Essential distinction |
| --- | --- | --- |
| P1 | A hierarchy whose internal higher-dimensional geometry is trained for window coverage and local capacity, rather than only for a global coordinate head. Use the R1 learned-routing and R2 conditional-prefix results to propose one precise mechanism for feeding local/window information back into coarse placement. | Separate learning a useful partition from allocating more parameters to its heads. Explain the discontinuous membership problem, the exact surrogate or alternating schedule, and how deployment freezes persistent windows. |
| P2 | Chart-conditioned access to source features **before** a narrow shared projection: low-rank conditional projections, hypernetworks or another concrete mechanism that competes with attention and the full-value gated head. | A FiLM layer after a lossy common projection cannot recover discarded distinctions. Select one deployable conditional projection and compare it with a full-information simpler head; count parameters, active arithmetic and chart state. |
| P3 | Compile or distill a useful finite placement operator into a cheaper static model. Work from your R2 landmark field and, where useful, M3's finite nonlinear operator. | Distinguish an optimization prior during training from iteration genuinely needed at inference. A student trained on a teacher has additional information and producer cost. Derive when coordinate approximation preserves ranking and when it does not. |
| P4 | Persistent chart-local multiresolution fields: investigate sharing coefficients or bases across windows versus allocating local field capacity. Connect the R2 factorized-field analysis to P1's fixed-window contracts. | Locally occupied addresses can reduce wasted capacity but do not remove projection aliasing or establish joint coverage. Compare against an information- and capacity-explicit dense local decoder; hold eligibility fixed for the mechanism test. |
| M1 | An exactly integrable pullback geometry as an alternative to numerical integration of an arbitrary coframe. Consider a bounded invertible high-dimensional map whose metric and local chart features come from the same explicit coordinates. Read M2's flow work. | Exact integrability removes a particular path/quadrature ambiguity, while a square Euclidean pullback is intrinsically flat. Hidden-space invertibility and metric conditioning do not certify a good 3D display. Expose those restrictions and the strongest ordinary-coordinate control. |
| M2 | Bounded overlap or multiprobe prefix addressing that repairs discrete boundary exclusions without an invisible candidate union. Use the R2 residual-code addresses, window-resolution analysis and M4's one-view/union distinctions. | Derive a useful sufficient condition or explicit failure for neighbor eligibility under a finite probe budget. Preserve deterministic insertion and separate selected-view quality, eligible coverage, deduplicated union and actual total payload. |
| M3 | A source-anchored internal memory operator: tie a small, fixed memory's relationships to training-source geometry and ask whether nonlinear propagation adds value beyond attending to the same memory. Read P2/P3's frozen mechanisms. | An abstract learned slot graph and a source-anchored memory are different priors. Compare meaningful, learned or suitably permuted relations without changing available source information; no arrival-batch graph or new dataset. Explain what computation cannot fold into a static head. |
| M4 | A persistent **region-level** view-selection architecture for multiple maps. Convert a pointwise selector into a usable window/region decision, or show precisely what information is missing. Consider a bounded set encoder over declared region summaries and a registered fallback. | A point query, a model-only registry request and a population-aware spatial viewport are different APIs. Fix which one is served, price its summaries and selection information, and distinguish deployable region decisions from per-record oracles and candidate unions. |

These directions are deliberately bridges between hypotheses that are already documented. You may conclude that the connection is redundant or unattractive. If so, derive the equivalence or tradeoff, preserve the failed idea, and identify the nearest useful discriminator rather than adding complexity to keep the proposal alive.

## Required depth and falsifiability

Use primary papers for every nontrivial borrowed claim. Read the actual assumptions, equations and strongest relevant baseline. Prefer several deeply checked sources to a broad citation list. Keep source results separate from your transfer and your own derivations. Check the existing literature index before proposing duplicate canonical notes.

Provide an explicit forward computation, tensor shapes, trainable/frozen state, routing/view API, gradients or alternating schedule, and release/insertion behavior. Derive one meaningful mechanism, bound, invariance or identifiability result and one constructive failure case. Show the strongest simpler comparator and explain residual differences in information, capacity, arithmetic and optimization. Use tiny synthetic CPU checks only where they genuinely test a mathematical or implementation claim; keep the original resource restrictions.

The proposed experiment must have one main question, one complete comparison, exact primary and diagnostic outcomes, null/equivalence handling, regional/tail outcomes and scoped stopping/continuation decisions. A useful local or hidden-space result must not be rejected only because a new global readout misses B15. Conversely, higher coverage, lower energy, more balanced cells or a smaller coordinate MSE cannot establish source-neighbor fidelity by themselves.

Every producer and consumer needs a declared contract. An existing 4M encoder, graph labels, teacher outputs, source prototypes, reference population or selector calibration is additional information where applicable. Unknown upstream exposure remains unknown. Do not quietly count a teacher's fit or a density scan as free because another proposed track might also need it. Specify exactly what would permit reuse, and provide standalone and incremental costs where that distinction matters.

## How this fits the 48-hour program

This round creates alternatives, not another funded tranche. Submit one bounded card that can either replace your selected breadth card within its current envelope or compete for a selected depth/integration slot. State which current card it replaces or which already-admitted result it requires. If no honest full comparison fits, label the proposal deferred and state the cheapest prerequisite that would make it testable.

Count all fits, pilots, producer work, projection, selector fitting, diagnostics and retained artifacts. A conditional request is not an admitted budget. Diagnostic continuation remains subject to the common cumulative 15% rule. A new primary contrast must be explicitly selected; it is not a relabelled diagnostic. Report scientific value and cost uncertainty separately.

Conclude with a short recommendation across your three rounds: what should receive the first scarce GPU allocation, what could follow a specific result, what should remain archived, and what evidence would change that ordering. The final coordinator portfolio may choose differently for coverage of distinct questions; document the tradeoff.

## Submission and independent review

Write only in your track directory, preserving all frozen earlier artifacts:

1. `round3-proposal.md`: self-contained architecture and bounded experiment card.
2. `round3-math.md`: detailed mechanism, counterexample and any scalar sketch.
3. `round3-sources.md`: claim-level primary-source ledger.
4. Optional `round3_*.py` and bounded CPU receipts.
5. `round3-manifest.json`: exact artifact hashes, recommendation and unresolved qualifications.

Send the coordinator the hashes, strongest surviving claim, strongest objection and proposed allocation. The independent reviewer will respond; you then get a revision round and a closure check. Preserve substantive disagreement rather than editing it out of the record. No proposal becomes empirically qualified through design review alone.
