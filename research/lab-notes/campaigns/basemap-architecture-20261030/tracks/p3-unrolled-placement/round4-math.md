# P3 round four mathematics: compile the complete canonical-input map

2026-10-30. This analyzes the direct-source alternative in [round4-proposal.md](round4-proposal.md). It does not assume that a trained R2 field exists or that compression will succeed. Teacher fidelity, source-neighbor utility and serving cost are separate quantities.

## 1. A smaller complete function, not a cheaper tail on the old producer

Let the qualified R2 teacher be `T(x)=H_T(z_T(x))`, for canonical x∈R^768. Its complete function is frozen, including trunk, source prototypes, temperatures, β, locations and six steps. The student receives x alone:

`a1=W1 x+b1`, `h1=SiLU(a1)`;

`a2=W2 h1+b2`, `h2=SiLU(a2)`;

`u=W3 h2+b3`, `s=Π_ball8(u)=[ζ32;y3]`.

Shapes are W1:512×768, W2:256×512, W3:35×256. Every student tensor trains. Neither the teacher's 371D features nor its prototype bank is an inference input. All 35 preprojection components still participate in the norm; outside the ball, `∂y/∂u_hidden=−8 u_display u_hidden^T/||u||³`. Removing the iterative field does not remove every hidden-to-display dependency.

The student has `(768*512+512)+(512*256+256)+(256*35+35)=534,051` parameters, or 2,136,204 FP32 weight bytes. Dense multiply/add work is `2*(768*512+512*256+256*35)=1,066,496` FLOPs per row, plus 768 SiLUs, bias and projection work. Relative to T's counted 7,447,680 leading operations, this is about .14320 of the leading work. Its actual latency ratio is unknown. Unlike R3, it removes the dominant frozen producer and the fixed source-memory scan.

At a smooth point the source Jacobian is

`J_s = DΠ W3 D2 W2 D1 W1`,

with D1,D2 containing the corresponding SiLU derivatives. The projection's norm is at most one, and `|SiLU'|≤1+1/e`, so a conservative Lipschitz bound is `L_s≤(1+1/e)² ||W3||₂ ||W2||₂ ||W1||₂`. There is no hard spectral constraint in the proposed fit; this expression is not a measured or certified small constant.

For the projection backward, use identity strictly inside (including zero), `8/r*(I−uu^T/r²)` strictly outside, and the registered interior identity choice at exactly r=8. At that boundary an inward radial one-sided difference tests the chosen convention; a central difference is not its derivative. The actual canonical reduction implementation and export bytes must qualify independently of these real-arithmetic formulas.

P and D start with identical parameters and use the same native loss. D adds `d(s,t)=||y-y_T||²/3+.1||ζ-ζ_T||²/32`, averaged over every repeated pair-event endpoint. If a node's endpoint multiplicity divided by twice the event count is ν_i, its extra output derivatives are `2ν_i(y_i-y_Ti)/3` and `.2ν_i(ζ_i-ζ_Ti)/32`. These derivatives propagate through **all** student layers. The teacher is detached. As in R3, positive-semidefinite curvature in output space does not make parameter optimization convex.

## 2. Complete raw input does not imply unrestricted representational access

Conditioned on the frozen teacher, T is a deterministic function of x. In the unconstrained squared-risk decomposition, `E Var(T(X)|X)=0`. There is no missing per-query teacher-side random variable. That does not remove the student's function-class restriction: its first linear matrix has a kernel of dimension at least 256. For every v∈ker(W1), `S(x+v)=S(x)` whenever both inputs are in the accepted domain. No amount of downstream distillation can recover a distinction already discarded by that fixed fitted first matrix.

The matrix itself is learned, so this is a task-dependent compression restriction, not a fixed arbitrary projection imposed on the data. A teacher depending on few linear combinations may factor through an appropriate W1 exactly. Conversely, low output dimension does not imply that such a narrow first linear stage can represent every smooth teacher.

Here is an explicit sphere-domain limitation. Let A be a symmetric 768×768 matrix with distinct eigenvalues in (0,1), and let a scalar teacher output be `t(x)=x^T A x` on the unit sphere. Suppose it factored through a matrix W whose kernel K has dimension at least two: `t(x)=g(Wx)`. Decompose x=r+k with r∈K⊥ and k∈K. For fixed r with ||r||<1, all k of the required norm have the same Wx. Equality for k and −k forces `r^T A k=0`; hence the cross block between K and K⊥ vanishes. Taking r=0 forces the quadratic form restricted to K to equal `λ||k||²`, so `A|_K=λI`. K would then be an eigenspace of dimension at least two, contradicting the simple spectrum. Thus even one output can require more first-stage linear access than this student provides. On any fiber with teacher range Δ, every student has uniform error at least Δ/2 on that fiber.

This is a constructive function-class warning, **not** a claim that the realized R2 teacher is that quadratic, that the corpus fills the sphere, or that its effective intrinsic dimension exceeds 512. The initial contrast cannot identify capacity versus optimization from a negative result. It does make the source-access restriction explicit rather than calling all raw-input MLPs information-equivalent after their first layer.

## 3. From coordinate approximation to ranks

For canonical teacher/student displayed coordinates t_i,u_i, let e_i=||u_i−t_i||. The reverse triangle inequality gives

`|d_U(q,j)−d_T(q,j)|≤e_q+e_j`.

For all eligible references, `E_R=max_j e_j`. A teacher boundary gap in ordinary distance

`g_B=d_T,(B+1)−d_T,(B)>2(e_q+E_R)`

preserves its complete top-B set and therefore the source-truth mass selected at that budget. It does not make that teacher set correct. The [R3 math](round3-math.md) and [revision](round3-revised.md) supply the finite-precision enclosure, tie and full-reference qualifications. The proposed audit reuses that specification: no squared-gap substitution, near-reference-only maximum, quantile trimming or source reranking.

A small **population mean** error is much weaker. Suppose, only for this derivation, that P is a training-population distribution with true expected displayed squared error m, and a deployment marginal Q satisfies `Q≪P` and `dQ/dP≤κ`. Then `E_Q e²≤κm`, so Markov and a union bound over one query and N references give

`Pr(any endpoint error>ε) ≤ min(1,(N+1)κm/ε²)`.

No independence between endpoint errors is needed for that union step, but each endpoint must have the stated marginal error bound. Combining with the rank condition yields

`Pr(top-B mismatch) ≤ Pr(g_B≤4ε)+min(1,(N+1)κm/ε²)`

(and the whole right side may be capped at one). The gap term and density-ratio bound are additional assumptions; neither is estimated by merely fitting a teacher. At N=1,000,000, ε=.001, κ=1, making the union term at most .05 would require `m≤.05*.001²/1,000,001≈5e−14`. This conservative illustration is not a corpus MSE threshold or a new promotion rule. It shows why a dense population can make an average-error guarantee uninformative.

The measured empirical training loss is **not** m. It uses a finite, repeatedly sampled graph-endpoint distribution, and the teacher itself was fitted on those rows. Generalization, sampling weights and data reuse would need separate justification. If Q puts mass outside P's support, no finite κ exists. No number of repeated labels on the same support repairs that logical gap.

## 4. An exact out-of-support witness within a simple student function class

Let all training inputs lie on the unit circle in coordinates 1 and 2, with coordinate 768 zero. Consider displayed maps

`T(x)=(x1,x2,x768)` and `U(x)=(x1,x2,0)`.

They agree on arbitrarily many training rows, all coordinate targets and all training-pair distances. The teacher is a useful exact embedding of this training circle. Linear functions can be represented inside the proposed SiLU network using the identity `SiLU(t)−SiLU(−t)=t` in pairs of units at both layers; the projection is inactive for these unit-bounded outputs. Thus the example is not caused by a missing student function class.

Now use unseen unit inputs on the circle in coordinates 1 and 768: query angle .30, true neighbor .31, distractor −.30. The teacher preserves their source distances. U gives the distractor exactly the query's coordinate because cos(.30)=cos(−.30), while the true neighbor differs. Top-1 source recovery changes from one to zero despite zero training distillation error. Hidden targets can be copied into a few ζ entries with the same construction and remain equally uninformative about the omitted direction on training support.

The missing direction is also visible in backpropagation: when every fitted x has `x_768=0`, the data-loss gradient `∂L/∂W1[:,768]=Σ_i δ1_i*x_i,768` is exactly zero for both native and teacher terms. Weight decay can change that column, but supplies no observation of the teacher's response in the missing direction. This does not force every trained model to fail there; it explains why more repeated labels on this support cannot identify the response.

This witness demonstrates missing support information. It does not predict these particular directions, a failure probability, or a real R2 teacher's quality. The old R3 small-gap construction supplies a separate failure: even **uniformly tiny** coordinate errors can replace all 15 nearest neighbors when the relevant gap is smaller still. Support failure and small-margin failure are different mechanisms.

## 5. Coordinate targets versus relational targets

The chosen target retains one qualified teacher frame. A relational alternative could match normalized pair distances or angles, as in Park et al. It may ignore frame differences that do not affect retrieval, but it does not avoid teacher label production and does not fix translation, orthogonal orientation or positive scale. All-pair equality on a finite point set is stronger than matching the sparse pairs actually sampled.

For example, a teacher chain at positions 0,1,2,3 and a student at 0,1,0,−1 have identical lengths on the three consecutive edges. The student's third point nevertheless collides with the first. A loss observing only those edges is zero while nonedge order differs. This is a warning about a sparse relation target, not a counterexample to enforcing every pair in a complete batch; if that batch contains the nonedge, its constraint can expose the failure. Finite batches still supply no all-future-input guarantee. Adding all pairs/triples also changes training work and sampling; it is not free because the teacher outputs were cached.

If a genuine uniform bound `|d_S/α−d_T|≤ε_d` held for every relevant query/reference pair with one fixed positive α, a teacher gap greater than `2ε_d` would preserve rank. Fitting mean normalized distances on sampled tuples establishes neither that uniform bound nor the fixed global α. Coordinate regression is selected here for an auditable single target and the existing finite-panel error bridge; it is not claimed universally superior. A relational-target comparison would require its own identical-architecture/native control and budget, so it is not an extra arm in this card.

## 6. Cost and amortization scope

The full student can remove most counted neural work, but host/device copies, kernel launches, projection, synchronization and allocation remain. FLOPs and parameter bytes do not certify the registered singleton p95 gain. End-to-end timings determine that endpoint. Mean/fixed additive accounting is used only for mean-work forecasts and break-even calculations; the R3 mean-to-quantile error is not repeated.

For a positive measured mean placement saving Δt, a standalone break-even illustration uses `N=(producer+consumer+required migration work)/Δt`. An incremental illustration may omit a previously charged compatible producer from *new* work, while retaining its scientific dependency. Research controls and failed tasks remain charged to the 48-hour study regardless of which costs a hypothetical later deployment would need. A 100M population migration, reference regeneration and index rebuild are not included in the clean1M experiment and cannot be presented as free.
