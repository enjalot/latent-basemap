# M1 round 2: independent adversarial review

**Recommendation: repair then test the minimal form as a conditional alternative; prefer revised R1 if only one M1 recipe is selected.** The proposed field is a legitimate bounded anisotropic operator. Its author correctly separates the Riemannian metric, the deployed nonmetric score and the displayed chart. The main mathematical derivations survive review. The important repairs are inexpensive: include the unchanged producer router, narrow attribution of a field win, and make the follow-up decision require utility against the strongest controls. No fourth body or extra full operator fit is required by this review.

Reviewed snapshot: [round2-proposal.md](../../tracks/m1-curved-geometry/round2-proposal.md), SHA256 **`6c478be4a46d436712120554f085e2ba59ee2ae01ed92c0a2fc94900084379f9`**, frozen **2026-10-30 05:17:38 UTC**; accompanying [mathematics](../../tracks/m1-curved-geometry/round2-math.md), [source record](../../tracks/m1-curved-geometry/round2-sources.md), [fixture](../../tracks/m1-curved-geometry/round2_checks.py), receipt and [manifest](../../tracks/m1-curved-geometry/round2-manifest.json). All five hashes matched. The six original R1 artifacts and seven revised R1 artifacts also still match their manifests. This review does not modify the [R1 closure](round1-closure.md) and used no other R2 draft.

The reviewer [independent checks](round2-independent-checks.py) and [results](round2-independent-results.json) replay the submitted JSON exactly and add an exact-architecture fold, a cap-routing counterexample, a low-rank derivative check and precision witnesses. They use pure Python with CUDA hidden, all four thread variables at one, nice 19, a 512 MiB address-space limit and ten CPU seconds. No corpus, checkpoint, trained model, tensor/device package, source-graph construction or queue action was used.

## Actual mechanism and serving contract

One frozen E32-scale producer supplies its existing 3D root and a 32D code `u`. An additional radial cap gives `z`. Three small operators learn from the same source-pair stream on that common frozen code: a full linear map, a coordinate MLP, and a field `R(z)` producing `A(z)=I+RRᵀ/(1+||R||²)`. The field evaluates three interior points of each segment. Squared action norms define a routing score; the weighted action vector supplies a chart feature.

The strongest plausible mechanism is a useful direction-dependent feature or routing correction on an already learned representation. The field cannot recover distinctions lost by the producer or by represented-code collisions. It may also help solely through its bounded, identity-centered parameterization, even without useful spatial variation.

The root is contract **F**. Named charts are **A**, specifically **point-selected named views** with top-one eligibility and discrete switching. Canonical preprocessing, producer, cap, operator, prototype codes and IDs, membership policy, shared head/tokens and similarity frames are release state. Insertion adds stored memberships/coordinates without changing that function. There is no query-time source-anchor index or population solve.

The initial chart release uses fixed A0 memberships; candidate native routing is a separate readout. A cold native placement must evaluate all sixteen prototypes before checking eligibility, costing 48 field-network evaluations, and then reuse the chosen segment. The three-call placement path is valid only after membership has been established for the same release and canonical record. The proposal discloses this distinction correctly. Arbitrary rectangles and continuous zoom remain unsupported; top-one sibling-transition residuals are N/A, not zero. The navigation contract is materially more complete than a list of hidden clusters.

## Independent primary-source audit

| Primary source inspected | Claim checked | What does not transfer |
|---|---|---|
| [Hauberg, Freifeld and Black, 2012](https://papers.neurips.cc/paper/4539-a-geometric-take-on-metric-learning.pdf), §2.1, Eqs. 4–5; §3, Eq. 6/Lemma 1 | Smooth positive tensors define local inner products; distance is obtained by minimizing path length. Their local-tensor discussion explicitly distinguishes straight/local approximations from metric distance. | This does not make the proposed three-node straight-segment energy a shortest-path distance, logarithm or projection. The proposal correctly declines those claims. |
| [Arvanitidis, Hansen and Hauberg, Latent Space Oddity](https://arxiv.org/pdf/1710.11379), §3, Eqs. 4–8; §4, Theorem 1/Eq. 10 | A coordinate generator induces `JᵀJ`; the stated stochastic generator has expected metric `J_muᵀJ_mu+J_sigmaᵀJ_sigma`. The actual geometric computation uses a boundary-value problem. | Smoothness alone does not ensure full tangent rank. The present pair-supervised field is not the pullback of the 3D head, and inherits neither generative reconstruction fidelity nor uncertainty semantics. |
| [Aigerman et al., Neural Jacobian Fields](https://arxiv.org/pdf/2205.02904), §3.1, Eqs. 2–4; §3.2/Algorithms 1–2 | Predicted matrices are converted to a vertex map by area-weighted least-squares gradient fitting and a mesh-specific Poisson solve, with translation fixed. Forward and backward require that mesh system. | A fixed segment feature supplies neither their compatibility projection nor their source-mesh information. Their pointwise matrix predictor does not make the complete method a source-free insertion map. |
| [de Haan et al., Gauge Equivariant Mesh CNNs](https://arxiv.org/pdf/2003.05425), §3.1, Eqs. 3–4; §3.2 and Appendix A | Gauge changes transform feature coefficients and kernels; neighboring geometric features require transport between tangent frames. | Choosing an SPD square root in a fixed latent basis is not gauge equivariance or parallel transport. The proposal's rotating-frame example and fixed-basis limitation are appropriately stated. |
| [Arvanitidis, Georgiev and Schölkopf, 2022](https://proceedings.mlr.press/v151/arvanitidis22a/arvanitidis22a.pdf), §4.1, Eq. 6; §4.2 assumptions | The conformal metric `(alpha*prior+beta)^(-2/d)I` makes its volume element inversely related to prior density. Approximation arguments assume a learned generative model/prior and specified data behavior. | These results do not establish source-neighbor recovery for a supervised anisotropic field or justify substituting a fixed straight segment for geodesics. |

The cited primary equations support the proposal's distinctions, not its future quality claim. I did not independently qualify either paper's software implementation; no recommendation depends on implementation equivalence. The exposed [04:06 evidence update](../../evidence/context-update-0406.md) supports the quoted native local 3D-versus-2D cohort numbers. Those are not neural field results, and the proposal does not incorrectly infer local-versus-global superiority from them.

## Mathematics and independent findings

Let `K=RRᵀ/(1+||R||_F²)`. Its eigenvalues are nonnegative and `tr K<1`, so `I≤A<2I`, `I≤G<4I`, and the stated rank restriction holds. The associated smooth tensor on all of R32 is uniformly comparable with Euclidean geometry and complete. None of that grants metricity to the finite score.

The proposal's score symmetry follows by pairing each quadrature node with `1−t`. Positive normalized weights give `||delta||²≤s3<4||delta||²`, `deltaᵀpsi≥||delta||²`, and the exact variance identity. Thus the feature cannot map a nonzero displacement into its own prototype. This is much weaker than injectivity between two non-prototype points. The submitted bounded-strip triangle counterexample and SPD fold reproduce exactly.

The continuous curl identity is also correct. Differentiate the segment integral and subtract the integral of `d[t A_ab(p+t delta)]/dt` to obtain

\[
\partial_b\bar\psi^a_p=A_{ab}(z)+\int_0^1t(\partial_bA_{ak}-\partial_kA_{ab})\delta_k\,dt.
\]

For the finite operator, the two terms in `J_psi−A(p)` each contribute at most `L_A||delta||/2`, yielding the stated bound. Integrating that bound on a convex ball proves the sufficient no-fold inequality. The stacked-vector norm argument similarly yields `L_D≤2+8L_A/sqrt(3)` on the radius-four code ball; no false triangle inequality is needed. These certificates concern the real operator and require a valid uniform derivative bound. Sampled curl or Jacobian values cannot replace that bound, as the proposal acknowledges.

A further restriction is useful when interpreting capacity: `tr G=32+2 tr K+tr K²<35`. At a fixed location the mean squared stretch over isotropic unit directions is therefore below **35/32=1.09375**. This is not a bound on source-neighbor recovery: a field can direct most of its available expansion toward the few directions that matter. It does show that the family has a tight shared anisotropy budget, not eight independently large eigenvalue changes.

For a matrix perturbation H, with `q=Rᵀdelta` and `d=1+||R||²`, the low-rank action derivative is

\[
D_R(A\delta)[H]=\frac{Hq+RH^T\delta}{d}-\frac{2\langle R,H\rangle}{d^2}Rq.
\]

Independent 32×8 checks at four scales, including R=0, agree with finite differences to **8.51×10⁻¹¹** normalized error. The denominator never approaches zero. This is a core derivative check, not a native network-backward qualification. The submitted 43-case receipt also reproduces exactly, including its **8.25×10⁻¹⁰** maximum normalized derivative discrepancy.

### A stronger fold: one actual SiLU neuron, with an integrable coframe

The author's fold belongs to the pointwise tensor family, without claiming exact width-64 realizability. There is a simpler counterexample inside the specified neural architecture itself. Set one hidden neuron to `SiLU(16−32 z1)`, route it to `R[0,0]`, and set every other weight/bias to zero. Then

\[
r(x)=\operatorname{SiLU}(16-32x),\qquad
A(z)=\operatorname{diag}\left(1+\frac{r(z_1)^2}{1+r(z_1)^2},1,\ldots,1\right).
\]

This field has rank-one deviation, satisfies every tensor bound, and is integrable: `f(z)=(integral_0^z1 A11(t)dt,z2,...,z32)` has Jacobian A and is injective because `A11≥1`. The intrinsic geometry is flat in those coordinates. Nevertheless, for prototype zero and the released three-node rule,

| Input on the first axis | Three-node first feature coordinate |
|---:|---:|
| 0.85 | 1.3978181309343751 |
| 1.0693397220012866 | 1.3978181309343751 |

The inputs are separated by **0.2193397220**, while the feature derivative at `.95` is **−2.3938888271**. A head receiving only that feature and the same chart token cannot separate the two in exact arithmetic. These are real-operator statements; they do not claim that a particular native FP32 kernel returns those exact decimals. The derivative reversal is robust and demonstrates folding by finite quadrature even when every row curl is zero. The proposed conservative certificate correctly fails here (`L_A≤70.4` is much too large for a unit-radius chart). This refutes no claimed universal theorem—the proposal already admits folds—but strengthens the reason to keep quadrature behavior separate from nonintegrability.

## Severity-ranked objections and repairs

### R2-1 — Medium: the unchanged producer router is missing from the decisive utility ledger

**Type:** incomplete simpler baseline. **Location:** proposal §§2, 5.

All learned controls operate after the new cap `z=u/sqrt(1+||u||²/16)`. The A0 router on z and the root-coordinate tree do not establish what was lost or gained relative to the producer's already trained native Euclidean metric on u. An injective cap can change memberships: in one dimension, query `u=3` and prototypes `1,6` have uncapped distances `2,3`, selecting the first. After the cap their distances are **1.42986, .92820**, selecting the second. Multiplying this axis by A0 does not repair the ordering.

A field could beat both learned capped-code controls while only repairing part of a loss introduced by the cap. That would be a valid conditional feature result but would not establish a useful replacement for the existing router.

**Minimal repair:** add native uncapped-u nearest-prototype routing with the same producer/prototype IDs and fixed root coordinates. Produce it alongside z during existing encoding/export; it needs no new body, operator fit or source truth. Report source coverage and actual payload before the cap, after the fixed cap/A0, and after each learned operator. Declare it descriptive or update the primary family prospectively; do not quietly add another uncorrected win. A field that does not improve the existing producer router at comparable payload should not be called an overall routing improvement.

**Closure evidence:** a named row in the contrast/cost ledger and an interpretation rule for a win among capped controls that loses to the producer router.

### R2-2 — Medium: beating full C does not by itself identify useful spatial variation

**Type:** mechanism attribution, not invalidity of the package comparison. **Location:** proposal §§2, 4–5.

The full linear C and equally parameterized coordinate MLP are strong, necessary controls. However, C is unconstrained and AdamW pulls its entries toward zero. The field is identity-centered and bounded, with decay of R tending toward I; the coordinate residual tends toward its fixed A0 base. These are different functional priors. A constant or nearly constant learned field can beat C because of those constraints or optimization, without spatial variation being useful. The same-field segment-versus-prototype head is a good test of the released feature change, but does not isolate why native routing improved.

The phrase “field variation” also needs an invariant quantity. Right multiplication `R(z)→R(z)O(z)` by an orthogonal rank-space matrix leaves A and G unchanged. Variation in raw factor entries is not variation in the metric.

**Minimal repair:** retain the current package controls and call their contrast a comparison of complete operator recipes. Add a descriptive same-field constant collapse for routing, for example `Abar=(1/16)sum_j A(p_j)`, fixed before scoring. Use `||Abar(z-p)||²` for every pair, and report A/action differences, not raw-R variation alone. This costs sixteen field evaluations plus a small stored matrix, not another fit. It tests dependence on spatial variation relative to that declared collapse; it does not prove superiority to every possible constant field. If no collapse diagnostic is funded, explicitly leave spatial-variation attribution open even after a field-versus-C win.

**Closure evidence:** a narrow contrast label and either the fixed collapse/readout or a clear unresolved-attribution statement. No fourth trainable operator is demanded.

### R2-3 — Low as a specification issue: integrability does not protect this finite rule from folding

**Type:** strengthened failure case and interpretation boundary. **Location:** math §§2–3, 5; proposal diagnostic panel.

The new one-neuron construction above lies inside the exact network family and has zero row curl. Therefore a low-curl result cannot identify an accurate coordinate integral, and a benign continuous metric does not protect the three-node feature. The existing example's width-realizability caveat is unnecessary for this stronger failure. The three-versus-nine-node panel is a useful diagnostic, but nine-node agreement is not a certificate either.

**Minimal repair:** add this case, or an equivalent actual-network construction, to the mathematical failure ledger and reference fixture. Label quadrature-induced folding separately from nonintegrability. Keep the released three-node rule fixed, and judge its actual displayed recovery and numerical stability; do not turn this into an adaptive solver or demand exact integration. A positive result may still be a useful finite nonlinear feature.

**Closure evidence:** the actual-network witness and a statement that zero curl/integrable geometry does not validate the finite chart. This is not a pretext for a family rejection or another training arm.

### R2-4 — Low, with a mandatory native admission gate: exact arithmetic invariances are not FP32 invariances

**Type:** precision wording and runtime verification. **Location:** proposal §§2, 4, 6.

Two statements need their arithmetic scope attached. The three models agree initially in real arithmetic, but represented FP32 R0 gives first-axis stretch **1.0999999993154292**, while represented FP32 C gives **1.100000023841858** under the declared FP64 action. This tiny difference is not a substantive unfairness; it means exact equality should not be asserted for the native path. Likewise, positive similarity scales and rigid transforms preserve ranks in real arithmetic. In FP32, even unit scale and translation by 1 map distinct pre-frame coordinates `0` and `2^-25` to the same emitted coordinate.

The current reference checks a scalar gain derivative, small-network endpoints and one full-shape forward. It does not qualify every weight gradient, the prescribed zero-output-weight initialization, mixed precision, or native batch parity. The proposal already lists the necessary future tests; retain them. At the specified initialization the first-layer task gradient is zero on the first step because W2=0, while last-layer gradients need not be zero. A test should distinguish this expected behavior from an accidentally disconnected field.

**Minimal repair:** qualify initial agreement and similarity invariance as real-arithmetic statements; include actual post-frame FP32 ties/rank changes in the native audit. Bind native parameter-gradient checks at both initialization and nonzero weights, signed-softplus/scale gradients, batching, reload and membership parity. The author already budgets these gates. No execution is authorized by this review's FP64 checks, and a tolerance must not permit arrival-batch-dependent memberships.

**Closure evidence:** precise wording and preserved native acceptance tests. The current fixtures can remain accurately labeled references.

### R2-5 — Medium: the conditional follow-up needs one explicit utility decision rule

**Type:** experimental decision and portfolio cost. **Location:** proposal §§5–6.

The card defines useful routing against both controls and individual chart superiority/noninferiority gates. The later phrase “if a primary mechanism survives” is broader. A significant field-segment-versus-prototype gain, or a field win over C alone, can occur while the coordinate MLP is better and cheaper. That is mechanistically interesting but does not by itself justify ten additional heads and a second producer. Similarly, a prototype-feature tie can leave a useful field/router package while removing the three-call segment feature from the explanation.

**Minimal repair:** state a Boolean follow-up rule separating utility from mechanism. For example, native routing must meet the declared margin/interval/payload requirements against both learned controls and the unchanged-router sanity check; or field-segment charts must meet the registered improvement and noninferiority conditions against both learned feature controls. The same-field head contrast determines whether the expensive segment feature merits retention. If only a narrower result survives, state which smaller follow-up is eligible or defer to portfolio selection; do not automatically purchase the whole 2.5-hour card. No favorable control may be dropped after outcomes.

**Closure evidence:** a short outcome-to-follow-up table, including “beats C, loses to coordinate MLP,” “segment beats prototype but loses to both complete controls,” and routing-only success. Keep selection conditional on these fits/support and keep the final allocation with the coordinator.

## Objective, comparison and cost audit

The fixed signed-softplus BCE and score derivative are correct. The differentiable moment penalty adds `.002(M−M0)/B` to each event's score derivative; M0 is legitimately detached because the producer is frozen. Graph weights enter positive sampling once, negatives are uniform ordered nonself pairs, and known-positive negative roles are retained. Disjoint common windows make the local chart-size proposal exact without overlap rejection. The four heads share both eligibility and accepted events. This resolves the objective ambiguities that affected R1's original submission.

Five 99% primary intervals are a conservative Bonferroni family construction. Conjunctive B15-superiority/B250/B2000-noninferiority gates do not require treating each conjunct as a separate opportunity to claim success; the corresponding intersection-union logic is appropriate. The remaining problem is the decision rule in R2-5, not a need to multiply the test roster. Query-family intervals still do not replicate support, fit or seed uncertainty. Exposure and current-reference truth restrictions remain essential; the old A4M maps are context rather than matched controls.

The parameter and principal dense arithmetic counts check out:

| Quantity | Verified amount / qualification |
|---|---|
| Field and coordinate operator | 18,752 trainable scalars each; 36,864 dense FLOPs per evaluation |
| Full C | 1,024 scalars; a more permissive matrix family with a different training prior |
| One chart head and tokens | 5,763 scalars |
| Deployed field recipe | 3,605,223 learned scalars + 720 prototype/frame scalars; 14,423,772 bytes at the stated FP32 storage |
| Cold native field route | 48 evaluations; 1,769,472 dense FLOPs, plus low-rank arithmetic and other excluded work |
| One complete field operator fit | 536,870,912 pair events; **59,373,627,899,904 forward dense FLOPs** before backward/actions |
| Four initial chart heads | 1,073,741,824 accepted events in total, with common events reused across arms |

The initial seven stage allowances sum to **2.00 hours**, and the follow-up to **2.50**. The 4.50-hour maximum is **9.375%** of 48 hours, an alternative within the earlier M1 envelope, not an extra allocation. Exact-producer reuse changes marginal initial cost to 1.55 hours while preserving the original producer cost/information. The scratch and retained-state tables explicitly exclude inherited source/scorer state, which still has to be priced at admission. The native constant/coordinate prototype caches, optional field-prototype cache, eligibility work and preprocessing are visible.

There is no measured evidence that these stages fit their forecasts. The repeated field calls, FP64 reductions, 98,304 total operator updates, 65,536 head updates, cache construction, scorer and bounded derivative panel all belong in the pilot/extrapolation. Especially preserve the whole-roster rule: common horizon reduction must be declared before quality, and irreducible qualification/scoring cannot be financed by dropping a decisive control. Diagnostic ceilings of .30 initial/.2325 marginal/.375 follow-up hours follow the stated 15% rule. R2-1/R2-2 are cheap extra router readouts that must be priced inside that ceiling, not added off ledger.

## Smallest useful test and R1-versus-R2 choice

The existing three-operator/four-head screen is a sensible minimum for the claims retained here. Add the inexpensive uncapped-producer and named field-collapse routing diagnostics; retain the complete full-linear and matched-coordinate controls. Fix all code/prototype/membership/head events, finish native qualification and measure cost before fitting. Do not add a new producer, geodesic solver, curl regularizer, field width grid or adaptive quadrature to rescue the initial hypothesis.

A win of the native field router alone establishes eligibility at its actual payload. A same-field segment/prototype difference establishes the usefulness of that feature change under a segment-trained field, not a discovered intrinsic coordinate system. A chart win over both simpler controls can support further work even if the field is nonintegrable, provided actual emitted 3D ranks and tail behavior improve. A tie with the coordinate MLP favors its one-query-call serving path. A negative qualified screen rejects only this frozen-code, capped, rank-eight, K16, three-node recipe at its tested work.

I agree with **R1 first if only one M1 branch is funded**. Its valid intrinsic metric and off-origin log supply a cleaner geometric mechanism; this R2 feature can introduce folds before the final 3D bottleneck even for an integrable field, and its native router repeatedly evaluates a network. This is a preference under uncertainty, not evidence that R1 will score better. R2 remains attractive as a bounded common-producer alternative, especially if E32 already exists, because its coordinate-MLP/control outcome is useful even when the field loses.

**Coordinator handoff:** the strongest insight is a compact, frozen directional field with a fully declared point-selected interface and direct coordinate control. The most serious comparison gap is omission of the unchanged pre-cap producer router, followed by overbroad follow-up wording. The minimum repairs require small diagnostic readouts and sharper decisions, not another neural-fit roster. The exact-network integrable fold is a reusable negative result. Neither the 2.00-hour first card nor the 2.50-hour follow-up is authorized or reserved by this review.
