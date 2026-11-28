# M1 round 2 revision: field utility, constant collapse and finite-rule failures

**Proposed screen, not admitted.** This revision addresses R2-1–R2-5 in the [frozen independent review](../../reviews/m1-curved-geometry/round2-review.md). It supersedes the corresponding baseline, attribution, arithmetic and follow-up clauses in [round2-proposal.md](round2-proposal.md); that original proposal, mathematics, source record, fixture and manifest remain unchanged. Unmodified architecture, exact pair objective, accepted-event streams, support/query roles and training horizons remain the frozen specification. No new fit is added.

The retained experiment has one common frozen E32 producer, three learned operators and four common-window chart heads. The field is a bounded directional operator with a specified point-selected interface. Its comparisons with the full linear and coordinate-MLP controls are **complete operator-recipe comparisons**, not automatic evidence that spatial variation or intrinsic curvature caused a gain.

## 1. Fixed architecture and test roster

The common producer supplies its existing root \(F(x)\in\mathbb R^3\) and Euclidean code \(u=[e,\beta v]\in\mathbb R^{32}\). The new capped code is \(z=u/\sqrt{1+\|u\|^2/16}\). Every learned second-round operator still receives exactly z.

The field network \(32\to64\to256\) emits \(R(z)\in\mathbb R^{32\times8}\), with
\[
A(z)=I+\frac{R(z)R(z)^\top}{1+\|R(z)\|_F^2}.
\]
The fixed three-node Gauss–Legendre operator computes \(s(p,z)=\sum_\ell w_\ell\|A(p+t_\ell\delta)\delta\|^2\) and \(\psi_p(z)=\sum_\ell w_\ell A(p+t_\ell\delta)\delta\), where \(\delta=z-p\). The three learned fits remain field, full linear C and equal-parameter coordinate MLP f. Each has 32,768 successful updates on the same global pair events. The four heads remain field-segment, same-field prototype-linear, constant-C and coordinate-MLP, each with 16,384 updates on identical frozen A0 windows and local pair events. The shared head is 40→128→3 including an eight-dimensional chart token.

Both global and local stages retain 1,638 positives and 14,746 negatives per accepted batch of 16,384, positive weights used once through sampling, hard targets, and unit accepted-event loss weights. Operators use the signed-softplus BCE plus differentiable pair-scale moment penalty in the original proposal. Encoder and operator freezing, AdamW settings, exact event keys, exposure gates and inherited source-truth requirements are unchanged.

Root remains contract F; charts remain contract A, **point-selected named views**, with top-one eligibility and discrete switches. The common-window release uses frozen A0 membership; the native-field release uses the field score. Neither supports arbitrary overview rectangles or continuous zoom. A cold native placement pays all 48 field-network calls for membership and reuses the chosen segment. Three-call direct placement requires release-bound membership already established for that canonical record. All these costs remain visible.

## 2. R2-1: retain the unchanged producer router

Add **U-native**: nearest prototype under the producer's already trained Euclidean metric
\[
s_U(x,j)=\|u(x)-u(p_j)\|^2.
\]
Use the same sixteen source-selected training prototype IDs and the same fixed root coordinates as every other routing readout. The uncapped u is formed in the producer's existing FP64 metric path before the new radial cap. Store the sixteen u prototypes in FP64. A query's u exists during its normal encoding; score it before discarding the temporary code. This needs no extra body, operator fit, source labels or source truth.

Here uncapped means before the **new second-round cap**; the producer's existing v cap and learned beta remain part of u. This is the existing learned producer metric, not raw source-space distance.

The decisive routing ledger is now:

| Router | Input / score | Status |
|---|---|---|
| **U-native** | Unchanged producer u; Euclidean distance | Descriptive baseline and required overall-utility guard |
| Capped A0 | z; fixed initial A0 distance | Descriptive cap-plus-initial-metric baseline |
| Full linear C | z; learned full constant matrix | Existing primary comparator |
| Coordinate MLP | z; learned coordinate differences | Existing primary comparator |
| Native field | z; three-node field score | Candidate |
| Mean-field collapse | z; fixed matrix from the same frozen field | Descriptive spatial-variation readout, defined below |
| Fresh root tree | Same producer root; fixed balanced sixteen-leaf tree | Existing cheap partition control |

All rows report source coverage, exclusion, actual payload distribution, and recovery when their eligibility is applied to the same root coordinates. Keep the original full-reference denominator and fractional tie policy. Do not pool their memberships.

The new cap is injective only in real arithmetic and can change nearest-prototype ordering even there. In one dimension, u=3 with prototypes 1 and 6 has uncapped distances (2,3), but capped distances approximately (1.42985750,.92820118). The A0 scaling on that axis does not restore the old ordering. Our new [fixture](round2_revision_checks.py) reproduces this example.

A win over the two learned capped-code controls that loses to U-native is a **conditional capped-code result**, possibly recovery of damage introduced by the cap. It is not an overall routing improvement. U-native is not a sixth positive primary discovery opportunity: it is a predeclared descriptive guard that can block the routing-utility decision. Its 99% paired interval is reported with that label.

## 3. R2-2: measure tensor variation and compare a fixed constant collapse

The field, full C and coordinate MLP have different functional priors despite shared pair losses and optimizer settings. AdamW on R pulls the field toward identity, decay on C pulls C toward zero, and decay on the coordinate residual leaves its fixed A0 base. The bounded field can therefore beat C while being effectively constant. That remains a legitimate recipe win, but cannot identify a benefit from spatial variation.

Before scoring, compute the single matrix
\[
\bar A=\frac1{16}\sum_{j=1}^{16}A(z(p_j))
\]
from the final frozen field at the fixed prototype codes, using an unweighted FP64 sum in stable prototype-ID order. There is no outcome-dependent reweighting, optimization or best constant selection. It satisfies \(I\preceq\bar A\prec2I\) and \(\operatorname{tr}(\bar A-I)<1\), although averaging can increase rank beyond eight. The collapse router uses
\[
s_{\rm collapse}(p,z)=\|\bar A(z-p)\|^2
\]
with the same prototypes, top-one policy and tie rules. It needs sixteen field evaluations once, one stored 32×32 FP64 matrix and cheap constant-transform routing thereafter. No fifth chart head is fitted.

If the field improves routing against this specific collapse at comparable payload, the result supports dependence on spatial variation **relative to this declared prototype average**. It does not beat the best constant bounded metric, separate optimization effects, or establish intrinsic curvature. A tie means that the measured routing benefit does not need variation beyond this collapse in the tested readout; it does not prove the field is constant everywhere.

Raw R variation is not the metric-variation statistic: \(R(z)O(z)\) gives exactly the same A for every orthogonal rank-space O. Report \(\|A(z)-\bar A\|_F\) and the action statistic
\[
V(p,z)=\frac{\sum_\ell w_\ell
\|(A(p+t_\ell\delta)-\bar A)\delta\|^2}
{\|\delta\|^2+10^{-8}}.
\]
The existing nodewise variance \(s-\|\psi\|^2\) remains a separate along-segment statistic. These are invariant to the right-factor gauge; none is a source-fidelity or curvature measure. Use the first 256 training-calibration IDs in the fixed hash order, crossed with all sixteen prototypes, for 4,096 fixed segments. This is part of the existing bounded diagnostic allowance, not a new corpus-quality panel or outcome-selected expansion. Exact coincidence contributes zero action difference.

The review also exposes a useful capacity restriction. For \(K=A-I\), \(\operatorname{tr}K<1\), hence
\[
\operatorname{tr}G
=32+2\operatorname{tr}K+\operatorname{tr}K^2<35.
\]
For an isotropic unit direction, the mean squared stretch is consequently below 35/32=1.09375. A field may concentrate its available expansion in useful directions, but it does not have eight independently large anisotropic scales. No new fit or regularizer is introduced to change that restriction.

## 4. R2-3: an integrable exact-network field can still fold under quadrature

The review supplies a stronger failure than our original pointwise-family witness. Use one hidden unit in the actual 32→64→256 SiLU network:

    W1[0,0] = -32
    b1[0] = 16
    W2[0,0] = 1
    every other weight and bias = 0

Only \(R_{00}(z)=r(z_1)=\operatorname{SiLU}(16-32z_1)\) is nonzero. Therefore
\[
A(z)=\operatorname{diag}(a(z_1),1,\ldots,1),\qquad
a(t)=1+\frac{r(t)^2}{1+r(t)^2}.
\]
Every row of this coframe is closed. The exact coordinate map
\[
f(z)=\left(\int_0^{z_1}a(t)\,dt,z_2,\ldots,z_{32}\right)
\]
is a global smooth bijection: a is smooth, bounded above by two and bounded below by one. Its Jacobian equals A, and G=A² is a flat pullback metric. Exact first-coordinate differences are at least the original first-coordinate separation.

Nevertheless, with prototype zero, the released three-node rule sends first-axis inputs .85 and 1.0693397220012866 to the same first feature coordinate, approximately 1.397818130934375. Our full-shape forward evaluation gives feature separation \(2.23\times10^{-16}\) for input separation .2193397220. Forward AD gives derivative −2.3938888271 at .95, agreeing with finite differences within \(5.81\times10^{-10}\). The corresponding exact integral is increasing. A small composite-Simpson diagnostic estimates its difference as .219339722402; injectivity follows from a≥1, not from that numerical estimate.

Thus **zero curl and exact continuous integrability do not validate finite quadrature**. This failure is induced by the finite chart rule, without nonintegrability or intrinsic curvature. The conservative no-fold condition still applies and correctly fails here: the network derivative bound permits \(L_A\le70.4\), far too large for these prototype radii.

The production rule stays three nodes. Three-versus-nine-node disagreement remains descriptive; agreement at nine nodes is not an accuracy or no-fold certificate. No adaptive integrator, exact integral evaluator, solver, width sweep or rescue regularizer is added. A positive result can still justify this finite nonlinear feature through its actual emitted 3D recovery. The counterexample invalidates a guarantee, not the entire learned-field family.

## 5. R2-4: real-arithmetic identities and the native admission gate

The prescribed initial models agree **in real arithmetic**. They need not be identical under the declared storage/cast policy. With FP32 R0 entries and FP64 action arithmetic, the first-axis field stretch is approximately 1.0999999993154292, while represented FP32 C gives 1.100000023841858. The difference is approximately \(2.453\times10^{-8}\). This is a numerical witness, not evidence of meaningful comparison bias. Report actual initial-score discrepancies and routing ties; do not silently adjust one model after outcomes to manufacture equality.

Likewise, chart-wide positive similarity transforms preserve within-view ranks **in real arithmetic**. With FP32 output, translation by one maps pre-frame coordinates 0 and \(2^{-25}\) to the same emitted value 1. Primary scores therefore use the actual post-frame FP32 coordinates. Native audits count pre-frame versus post-frame collisions, tie mass and cutoff-rank changes separately. Harmless mathematical invariance is not a reason to skip the emitted-coordinate census.

Retain the original numerical admission thresholds: fixed-R FP64 core relative tolerance 1e−10 plus absolute 1e−12; full FP32-network/FP64-core normalized tolerance 1e−5; selected directional parameter/endpoint gradient tolerance 1e−4. The native test set must include:

- The exact prescribed zero-output-weight initialization and nonzero first/output-layer weights; both layers' weights and biases.
- Signed-hard-label softplus and the differentiable pair-scale moment, including positive and negative targets, zero and near-zero score, and numerical tails.
- Coincidence, near coincidence, antiparallel and near-cap inputs; represented-code collisions kept separate from primitive failures.
- Actual FP32 code/node casts, FP64 action/reduction, FP32 head/frame output, and post-frame score ties.
- Canonical singleton/batch/permutation/reload equivalence, stable ties and **identical memberships for the same record/release**. A numerical tolerance cannot excuse arrival-batch-dependent eligibility.

At initialization W2=0, so the first-layer **task-loss** gradient is zero on the first step; output-layer gradients need not be zero. AdamW can still change nonzero first-layer weights through decay. The test must distinguish this expected task-gradient structure from a disconnected network.

The new bounded reference explicitly differentiates selected W1, b1, W2 and b2 entries through the actual 32→64→256 field, three-node score, signed-softplus loss and scale penalty, at both prescribed initialization and the nonzero witness. Its two-event toy gradient check is not the production event-ratio sampler. Maximum normalized parameter-gradient discrepancy is below \(3.5\times10^{-11}\). It confirms zero first-layer task gradients and nonzero output-layer gradients at initialization. Scalar FP32 packing reproduces the two arithmetic witnesses above. These remain standard-library references, not qualification of every parameter, a tensor backend, AMP, device kernels or serving throughput. Native admission stays open.

## 6. R2-5: utility gates and the one full follow-up

The five original primary contrasts remain unchanged, with 99% individual intervals and the previously specified conjunctive superiority/noninferiority interpretation. U-native and mean-field collapse are labeled descriptive readouts; they do not become extra uncorrected positive discoveries. Query-family intervals still do not replicate fits, supports or seeds.

Use the following Boolean gates:

- **E:** exact native/arithmetic and complete-roster cost admission pass; source truth is compatible; global and per-chart exposure requirements are met; relevant records have valid outputs. A failed E blocks an interpretation or expenditure decision.
- **R:** native field routing has at least 10% relative point-estimate reduction in excluded source15 mass versus **each of C, coordinate MLP and U-native**; each 99% interval's lower bound for reduction exceeds zero; and mean/p95 payload are each within ±10% for every comparison. The two learned-control contrasts remain primary; the U-native requirement is a conservative overall-utility guard.
- **D:** field-segment common-window B15 beats **both C and coordinate-MLP heads** by at least .5 point in the point estimate with 99% lower bound above zero, and each comparison has corresponding 99% lower bounds above −1 point at B250 and −2 at B2000.
- **S:** the same B15 improvement and tail noninferiority conditions hold for field-segment versus the same-field prototype-linear head. S determines whether this experiment provides evidence for retaining the more expensive segment feature.

For R, compute the relative planning margin from the ratio of mean excluded masses; use the paired interval for their absolute difference to test direction. A comparator with zero mean exclusion cannot be improved by the required relative margin, so that comparison fails R rather than dividing by zero. Empty/invalid payload comparisons are flagged and cannot satisfy the gate.

For the complete ten-head/two-space 2.50-hour follow-up, eligibility is now explicitly **E AND R AND D AND S**. This is deliberately stricter than requiring one interesting contrast. It is a portfolio-spending rule under a fixed 48-hour total, not a theorem that other outcomes are scientifically useless. Passing it permits coordinator consideration, not automatic allocation.

| Initial outcome | Interpretation | Allowed next step under this card |
|---|---|---|
| Beats C, loses to coordinate MLP | Field recipe lacks utility against its strongest matched-size alternative | No full field follow-up; retain the cheaper-control result |
| Segment beats prototype, loses to both complete feature controls | A feature-change effect without demonstrated package utility | No full follow-up; record mechanism result only |
| Beats capped learned routers, loses to U-native | Possible recovery of cap-induced damage | No overall routing claim; R fails |
| R passes, D fails | Useful routing at declared payload; actual common-window display utility absent | No automatic ten-head expansion; coordinator may consider a separately costed routing-only substitution |
| D and S pass, R fails | Useful common-A0-window feature; native routing utility not established | Keep the valid common-window product; any transfer-only follow-up needs a smaller prospective substitution |
| D passes, S fails | Useful package may not require segment integration | No full segment card; investigate the cheaper prototype feature only through a new registered decision |
| R/D pass, collapse ties native field | Utility need not depend on variation relative to the declared collapse | No claim that spatial variation caused routing utility |
| E, R, D and S all pass | Coupled routing/display utility with evidence for the segment feature | Complete 2.50-hour card eligible for coordinator selection |

A dominant cheap root-tree result must remain visible to the coordinator and can make the field unattractive even when its registered gates pass. No favorable control is dropped. Smaller substitutions in the table have **zero reserved cost and no automatic execution authorization**; they cannot silently spend the unused part of the full card. Negative qualified findings reject only this code/cap/rank/K/quadrature/horizon recipe. Inadequate exposure or incompatible payload is not a family-wide negative.

## 7. Cost ledger changes, unchanged ceiling

The initial roster still contains one common producer, three operator fits and four chart heads. U-native adds sixteen 32D FP64 prototype codes: **4,096 bytes**. Mean-field collapse adds a 32×32 FP64 matrix: **8,192 bytes**, plus sixteen one-time field evaluations, **589,824 dense FLOPs**, before matrix accumulation. Their prototype IDs are shared. Stream uncapped query codes in the existing export; do not retain a second full u cache. Two extra top-one reference-membership arrays cost **8 MB at one million records** with uint32 IDs, before metadata; root coordinates and source truth are reused.

Price both extra routing/source-coverage/root-filtered-recovery readouts, the fixed A/action panel and their exports inside the initial diagnostic ceiling. Revised initial forecasts:

| Stage | Hours |
|---|---:|
| Native qualification and cost-only pilot | .15 |
| Exact common E32 producer, if not already funded | .45 |
| Three operator fits | .35 |
| Four common-window heads | .35 |
| Prototypes/caches/tree/frames/export | .15 |
| Scoring and bounded diagnostics, including both new routers | .18 |
| Failure/measurement reserve | .37 |
| **Total standalone** | **2.00** |

The added .03-hour scoring allowance comes from reserve; it is a forecast, not measured evidence. Exact producer reuse still gives 1.55 hours marginal cost, with its original .45-hour work/information recorded elsewhere and never charged twice. Diagnostic-only ceilings stay .30 hours standalone or .2325 hours marginal. Both new router readouts and the tensor/action panel consume those ceilings. If they do not fit, reject or prospectively reduce the common permitted workload; do not remove a decisive baseline after quality.

If the explicit full gate passes and the coordinator admits the follow-up, its roster remains three native MONET heads, plus an exact OpenAlex common producer, three operators, four common-window heads and three native heads: **ten additional heads**. All native comparisons retain both C and coordinate MLP; native eligible pair distributions differ, while accepted counts/objective/horizons match. The four native B15 primary contrasts retain 98.75% intervals and their conjunctive tail gates.

Follow-up forecast becomes .45 producer + .35 operators + .90 ten heads/frames + .38 projection/scoring including the extra routers + .15 native qualification/serving + .27 reserve = **2.50 hours**. The .375-hour diagnostic ceiling stays fixed. Initial plus conditional maximum remains **4.50 hours**, as an alternative inside M1's previous envelope and the shared 48-hour portfolio. The whole-roster measured admission rule, scratch/retained-state ceilings and CPU-cost requirements remain unchanged.

## 8. Verification and remaining unknowns

The new [reference script](round2_revision_checks.py) and [receipt](round2-revision-checks-results.json) are pure Python, one worker, all thread environment variables one, device visibility empty, with 512 MiB address-space and ten CPU-second process limits. They execute the actual network-shaped failure, selected loss gradients, cap-router counterexample, right-factor gauge identity and FP32 arithmetic witnesses. No model fit, corpus array, trained checkpoint, source graph, accelerator, queue or protected outcome was accessed.

The original first- and second-round artifacts are hash-checked unchanged in the revision manifest. Native backend qualification, actual utility/exposure, complete measured cost, large-reference density and arbitrary overview navigation remain open. The preference remains **revised R1 first if only one M1 recipe fits**; R2 is a bounded conditional alternative, with a useful direct-coordinate-control outcome even if the field loses.
