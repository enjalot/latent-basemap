# Second independent architecture round

Coordinator assignment template. Begin only after submitting the first-round researcher revision; first-round review closure continues separately. The research window still ends October 30 at 10:40:17 UTC. No GPU or corpus work is authorized.

The first round established useful architecture contracts and exposed several conflated explanations. The second round broadens the actual hypothesis space. Do not merely add a layer, another citation or a larger hyperparameter grid to the first model. Investigate a materially different computational mechanism within the assigned theme. The result may replace, complement or be less promising than the first proposal; all three outcomes are useful if supported.

Each researcher remains independent of the other researchers' unpublished second-round proposals. Read your own first review and revision, the [common brief](brief.md), [comparison contract](comparison-contract.md), current public campaign reports and primary literature. Your reviewer will audit this second proposal independently after submission. Do not read their developing review.

## Assigned directions

| Track | Second-round question | Main alternative explanation to confront |
| --- | --- | --- |
| P1 | Hierarchical conditional computation: learned routing trees, progressive local residuals or sparse experts that allocate capacity at several scales inside the model. | Better partitions or extra resident parameters may explain the gain; depth and sparsity do not certify unseen boundary coverage. |
| P2 | Attention before an early information bottleneck: multiple source-feature views, input-dependent latent interaction and chart queries that can access distinctions lost by a single 32D stem. | Tokenization, information access or nonlinear feature expansion may explain a gain attributed to attention. Fixed embedding-axis tokens require a justification. |
| P3 | Amortized placement against a fixed learned multiscale landmark field, using a bounded nonlinear solve or coarse-to-fine correction. | A static decoder may learn the same placement more cheaply; solving a field energy does not establish source fidelity, and nonconvex branch choices may be unstable. |
| P4 | Multiresolution neural fields: Fourier/sinusoidal bases, sparse learned grids or factorized feature planes for local detail. Choose one concrete mechanism after comparing the candidates. | More parameters or an altered input basis may explain a gain; low-dimensional coordinate-field results do not transfer automatically to 32D/768D embedding inputs. |
| M1 | Spatially varying anisotropic geometry: learned local metric/frame fields that influence routing and chart decoding, beyond one constant-curvature product. | A pointwise metric is not automatically an integrable global coordinate map; arbitrary frame choices and path dependence can create false geometric claims. |
| M2 | Compositional discrete addresses inspired by quantization and rate–distortion: learned codebooks/prefixes with a shared conditional decoder and deterministic insertion. | A large number of possible code combinations is not an equal number of independently learned charts; balanced codes or reconstruction distortion need not preserve source neighbors. |
| M3 | A genuine input-conditioned operator on a fixed small learned memory graph: nonlinear message passing, resolvent computation or learned diffusion inside each point's forward pass. | Fixed linear mixing may fold into a head, and input-conditioned attention/MLPs may provide the same benefit more cheaply. The memory graph must not depend on the arrival batch. |
| M4 | Multiple-map representations and learned view selection: retain several complementary coordinate views to cover relationships one map cannot display. | Oracle selection or a union of candidates can create apparent gains that a deployable single-view decision cannot reproduce; view/storage cost and excluded mass must remain visible. |

These assignments are directions, not prescribed conclusions. If a theme is mathematically empty or its strong control makes it unattractive, show that clearly and develop the nearest defensible alternative. Do not declare a whole family impossible from one counterexample.

## Required research depth

Read primary method equations and assumptions, including at least several sources materially beyond your first bibliography where relevant. Use official papers and implementations. Separate what the source proves or demonstrates from your proposed transfer. A small set of deeply checked sources is preferable to a long related-work list.

Work through at least these pieces:

- An explicit forward computation, tensor shapes, trainable/frozen state, how the high-dimensional information reaches the displayed coordinates, and the F/A interface.
- A mathematical mechanism with its assumptions. Derive a meaningful Jacobian, approximation/rank property, invariance, complexity or sufficient condition that distinguishes the proposal.
- A constructive failure case. Explain whether it invalidates a formula, an interpretation or merely a universal guarantee.
- The strongest simpler comparator with the same information. Explain what remains different in parameters, active arithmetic, optimization and eligibility.
- A deployable routing/view-selection rule. Oracle choices can be diagnostic upper bounds only.
- A small CPU reference sketch or algebra check when useful. Do not claim it establishes corpus quality or production arithmetic parity.
- A bounded first discriminator and the one conditional follow-up it could justify. Account for all mandatory arms and inherited information. It must compete for the existing track envelope, not expand the aggregate 48-hour budget.

For sparse or multiresolution models, separate total resident parameters, active parameters, lookup bytes, training examples per local component and stored reference state. For solvers/operators, count sequential evaluations and actual state matrices, not only weights. For multiple maps or codes, count memberships and complete view payload; no invisible candidate union.

## Artifacts and review

Write only in your assigned track directory:

1. `round2-proposal.md`: stand-alone second mechanism, primary equations, source links and costed experiment card.
2. `round2-math.md`: extended derivations/counterexamples where needed.
3. `round2-sources.md`: claim-level reading record and limitations.
4. Optional small `round2_*.py` and JSON receipts, with the original CPU restrictions.
5. `round2-manifest.json`: frozen artifact hashes and a concise result/unknowns summary.

Preserve first-round artifacts. On submission send the coordinator the proposal path, strongest surviving idea, strongest objection, minimal discriminator and the proposed choice between first/second-round recipes. The coordinator will request a new adversarial review, then a researcher response and closure check.

The review should ask whether the proposal supports a useful, falsifiable experiment, not demand certainty before allowing exploration. The final portfolio will retain alternatives and negative findings in a searchable record even when they receive no GPU allocation.
