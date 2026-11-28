# Architecture research findings

**Research synthesis, October 30, 2026.** Eight Astra researchers developed four rounds of proposals and analyses, with independent adversarial reviews and researcher responses. The [status registry](status.json) records each closure. These are literature, mathematical and specification findings; no architecture was trained on a corpus in this session. The [48-hour program](program-48h.md) selects eight initial comparisons and explicit conditional follow-ups.

The main opportunity is to learn a reusable internal representation that supports several operations: an overview, source-coherent window selection, and detailed coordinates in the chosen window. A single tiny display head need not be responsible for all three. The research must establish which internal computation helps each operation, and what its complete serving cost is.

## A model can contain the hierarchy

```mermaid
flowchart LR
    X[Canonical source embedding] --> E[Shared encoder or source-token bank]
    E --> H[Learned higher-dimensional state]
    H --> O[Persistent overview coordinates]
    H --> R[Frozen routing or named view selector]
    E --> D[Conditioned local decoder or bounded placement solver]
    H --> D
    R --> V[Declared view ID and frame]
    V --> D
    D --> Y[Persistent local 2D or 3D coordinates]
```

This is an interface map, not a selected architecture. Different tracks replace different boxes. Combining every proposed mechanism would make attribution and the 48-hour budget worse. A useful integrated follow-up first selects a backbone and one local mechanism, then keeps a control that removes the new component without changing the information it receives.

The hidden state need not be materialized for every served record. A compact release plus streamed decoding has a different cost from retaining a 32D code for 100M records. Similarly, a named chart can remain deterministic while its point-selection rule is discontinuous. A chart selected from a source embedding does not automatically define the right view for an arbitrary overview rectangle. The [navigation contract](navigation-contract.md) makes those capabilities explicit.

## What the first reviews changed

| Track | Surviving first idea | What the adversarial review made concrete |
| --- | --- | --- |
| P1: latent atlas | Learn a higher-dimensional code and use it for persistent membership and a shared local decoder. | Learned32 versus PCA32 tests learned features; a matched learned2 comparison is needed to attribute a benefit to dimension. Score overview and local coordinates inside identical windows to separate filtering from placement. |
| P2: attention | Mix per-point relations to fixed anchors, then decode an internal code and local coordinates. | Fixed-query attention pooling has an exact gated-pooling form. The decisive control must preserve the full information interface and compare the dynamic interaction block with a nonlinear MLP. |
| P3: unrolled placement | Use a finite sequence of learned corrections with a declared energy and gradient path. | A lower internal energy can worsen neighbor order. A nonlinear static decoder is the first comparator; shared versus unshared correction parameters is a separate question. |
| P4: joint code and decoder | Train the coarse code with both a geometric objective and the displayed-coordinate objective. | The gradient control must continue latent training while stopping only display gradients. The raw-input bypass must be equally available to the comparator. |
| M1: curved geometry | Use bounded product geometry and off-origin local charts. | Compare chart transforms on the same curved code before crediting curvature. Stable tangent-input formulas and gradients are specified; actual tensor/device arithmetic remains unqualified. |
| M2: transport and flow | Train a structured router and use a conditional flow to parameterize local placement. | The graph-free transport control has an exact softmax form. Soft balance does not imply useful hard memberships. Ambient invertibility does not guarantee good displayed coordinates. |
| M3: spectral fields | Distill multiscale fields from the existing source graph into a pointwise model. | A fixed linear mixer is a supervision prior, not a novel inference operator. Query attachment error must be separated from student error using the attachment rule the system would actually serve. |
| M4: overlapping charts | Train chart transitions while preserving useful local geometry. | Raw overlap MSE can improve by shrinking coordinates. Use similarity-invariant alignment measures and a bounded, sufficiently expressive post-hoc control; continuous camera motion is not implied by point correspondences. |

Original claims, objections and responses remain in the [track folders](tracks/) and [reviews](reviews/). Closure accepts a repaired design as testable; implementation, cost and empirical benefit remain separate open questions.

## What the second round adds

All eight second proposals and researcher responses are frozen, and their independent closure checks are complete. They are alternatives within the same budget, not eight additional automatic allocations.

| Track | New mechanism | Decisive question |
| --- | --- | --- |
| P1 | Nonlinear transformations composed along frozen tree paths, with persistent prefix views. | Does composition help beyond additive prefixes or a dense conditioned head on the same windows? |
| P2 | An injective source-view bank, attention before a 32D code, and local heads that can read the original bank. | Does content-dependent mixing help, and does local access help separately from attention? |
| P3 | Six multiscale landmark range-stress corrections. | Can a finite geometry-aware computation beat a stronger static decoder with the same ranges and source input? |
| P4 | Learned projected feature planes at four resolutions, with a full-input bypass. | Does local coefficient allocation help beyond fixed Fourier features and equal resident dense capacity? |
| M1 | A bounded anisotropic coframe field with a fixed segment computation. | Does spatially varying geometry help beyond a full constant metric or an ordinary coordinate network? |
| M2 | Residual-code prefix addresses and shared token-conditioned placement. | Does compositional sharing help beyond untied prefix tables and continuous controls? |
| M3 | Six nonlinear diffusion steps on a fixed small learned memory graph. | Does a genuine input-conditioned operator help beyond matched attention and residual MLPs? |
| M4 | Three complementary coordinate views and an input-only view selector. | Does the actual selected scene improve recovery beyond independent views and a matched wide map? |

The reviews are again finding distinctions that matter to the experiment. A shared narrow first projection can hide inside a nominally full-input MLP. Complete marginal grid visitation can leave an unseen combination unidentified. A finite path quadrature can fold even when the underlying local field is integrable. A multiple-map affinity score can improve without any single displayed view achieving that score. These observations constrain claims and repair controls; they do not forecast which model will win.

The [literature map](literature-map.md) links twelve concise primary-paper notes and all four rounds' reading records. The [third round](round3-brief.md) connects the mechanisms to persistent windows: conditional source projection, window-driven coarse learning, operator compilation, local coefficient sharing, exact pullback coordinates, bounded prefix overlap, anchored memory and region selection. The [idea catalogue](idea-catalog.md) preserves all32 round submissions, including analyses that recommend no additional GPU fits.

## What the later rounds resolved

| Question | Surviving result and its limit | Program consequence |
| --- | --- | --- |
| Does higher internal dimension help? | AtK16, an affine router's relative-logit rank is at most15. Learned32 can change training opportunity without proving32 stored routing coordinates are necessary. The code remains relevant to metric/decoder consumers. | Make a matched learned2/32 primary mandatory, with exact shared initialization/events or a fresh pair. OptionalK64 tests finer routing separately. |
| Can local heads recover information compressed out of an overview? | Chart-conditioned source projections and full-value gates offer different access. A32-anchor attention mixer still sees only32 source projections even when its output has a raw-value bypass. | Keep the full-information attention/Gated-MLP discriminator; test local source access as its own question, including a retained qualified overview when appropriate. |
| Can an elaborate placement solver become a cheap network? | Compiling only P3's small correction head saves about.665% of counted full-projector operations. A direct-source student removing the producer saves85.68% on paper, but matching training targets can coexist with an unseen false-neighbor collision. | Keep the static comparator in the initial solver test; reserve whole-projector distillation for a qualified teacher and measure complete latency and source-neighbor retention. |
| Can local fields allocate more useful capacity? | Shared chart tables trade resident storage against per-chart paging; compiling tables can erase the storage saving. Occupancy-based sparse allocation is optimal only under a stated white-coefficient prior and can neglect rare required corrections. | Test joint geometry/display feedback first. Archive adaptive allocation pending evidence that localized capacity is the actual limitation. |
| Does an invertible or curved hidden map guarantee good windows? | Explicit bounded residual coordinates remove path ambiguity but define a flat Euclidean pullback. Rank/eligibility guarantees require margins against all competing points/prototypes; a3D projection lacks a lower-distance bound in general. | Retain the curved first comparison for distinct geometry coverage and ordinary bounded coordinates as an alternative. A vacuous certificate is not empirical model failure. |
| Can addresses avoid crowding? | Finite-radius spill conditions coexist with arbitrarily close boundary failures. Variable-depth addresses redistribute resolution but, under the stated iid query/reference model, cannot beat theN/K expected selected-load floor or prevent arbitrary future same-cell overload. | Keep sharing versus untied/continuous placement first. Spill and variable-depth routing are alternatives with explicit payload costs, not proofs of100M capacity. |
| Does multiscale internal computation need a multigrid solver? | The R3 normalized source-memory energy is well conditioned. A half-step already preserves the simplex and contracts by1/2; a legal coarse correction can require a positivity scale near4.51e−6. | Defer multigrid fits. Preserve the derivation and stronger flat control; require evidence of useful unresolved slow modes before paying for hierarchy. |
| Can a system know when no view is adequate? | A finite population-bound registry can distinguish all-view inadequacy from insufficient evidence under explicit sampling assumptions. At the proposed thresholds, even zero observed errors require94 calibration families per region; insertion changes invalidate the population qualification. | Test actual selected views first; retain region selection/calibration as conditional research. An oracle or aggregate multi-map score is not a displayed-view result. |

The exact proofs, source assumptions, counterexamples and reviewer repairs are in the linked track math/review files. Several improvements are opportunities for an experiment, not predictions of a win. In particular, M3 R2's512-dimensional private operator state is a collection of learned slots trained through a3D objective; it is not automatically a source-faithful512D map. A high-dimensional code supervised for geometry, a larger hidden layer and a larger output coordinate space answer different questions.

Static algebraic compilation also has a precise scope: it can remove redundant inference operations without erasing differences in training parameterization, numerical rounding, retained state or full-system memory. Operation counts bound neither p95 latency nor actual deployment savings. Actual emitted coordinates, canonical routing and complete serving measurements remain the application evidence.

## What this says about universality

More source samples, a larger model, more optimization, a denser reference population and more view-specific state are five different axes. A flat 2M→4M curve alone cannot identify the limiting one. Approximation theory supports testing useful structure and shared local computation under explicit assumptions; it does not promise that a source-faithful global 2D target exists or that a particular training objective will find it. See [capacity theory](capacity-theory.md).

For a fixed query and full-reference target, local recovery has two losses: neighbors excluded by the selected window, and eligible neighbors placed too far away. A hidden geometry improvement may reduce the first while a decoder improves the second. Both are visible in `1 − recovery = excluded mass + eligible-but-missed mass`. Increasing chart count also changes payload, resident capacity and training examples per chart; it is not a free quality gain.

Current external campaign evidence supports taking these alternatives seriously: native neural3D improves registered1M-reference comparisons in both spaces, yet substantial dense-population failure remains. The [06:45 snapshot](evidence/context-update-0645.md) separates source-support, anchor-selection and fixed-overview local-chart effects. The [final planning snapshot](evidence/context-update-final.md) adds a positive OpenAlex width-by-dimension interaction at1M whose interval includes zero at4M. MONET's corresponding width result and some complete insertion timings remain unfinished. These are context, not an architecture winner. Final execution must refresh the still-running campaign's final outcomes.

The current campaign is making useful progress against the earlier narrow-evaluation trap: it separates current-density targets from original targets, has matched insertion/objective and local-chart controls, reports several retrieval budgets and preserves resource-limited cells. Its fixed-fit intervals still do not replicate support draws or optimization seeds, and incomplete timings/cells cannot establish deployment readiness. The architecture program inherits those lessons while making internal geometry, local access, explicit computation and selected-view usefulness separately testable.

## What a useful negative result must retain

An experiment can establish that a particular operator adds no useful benefit at a measured cost, that a router works but the decoder loses its advantage, that an internal representation improves while the display objective fails, or that the chosen recipe was underexposed or numerically invalid. These outcomes should have different labels. The [comparison contract](comparison-contract.md) keeps validity, mechanism, utility and promotion separate and permits one bounded, prospective diagnostic within an allocation. It does not require every exploration to win tight recall before its mechanism can be understood.
