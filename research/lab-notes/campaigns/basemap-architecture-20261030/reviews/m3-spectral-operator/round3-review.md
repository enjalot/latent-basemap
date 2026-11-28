# M3 round 3 independent review

**Decision: repair the outcome/reporting specification, then consider the complete minimal factorial for a selected depth allocation.** The source-memory operator is a genuine nonlinear inference architecture. Its main stability and simplex arguments are sound, its relation-only permutation is meaningful, and the attention arm receives the relevant source information. I found no mathematical reason to reject the mechanism. Two medium-priority specification defects and one small arithmetic error need a preserved revision. Corpus utility, production correctness and complete runtime remain unqualified; those are future admission/results, not newly discovered design failures.

Reviewed on October 30, 2026 by `/root/review_m3_spectral`, independently of developing third-round peer drafts. The reviewed [proposal](../../tracks/m3-spectral-operator/round3-proposal.md), [math](../../tracks/m3-spectral-operator/round3-math.md), [sources](../../tracks/m3-spectral-operator/round3-sources.md), [recipe](../../tracks/m3-spectral-operator/round3-recipe.json), scalar code/receipt, manifest and separately frozen [06:45 context addendum](../../tracks/m3-spectral-operator/round3-context-addendum.md) were read. The addendum accurately distinguishes native insertion support from this operator and does not alter the factorial. The companion [independent checks](round3-review-checks.json) verify the supplied principal hashes and preservation of earlier reviews/shared audits. No corpus or trained model was loaded, no GPU or source-graph work occurred, and no active campaign state changed.

## Actual mechanism and contract

An 8,192-row training-only producer selects 64 frozen source anchors. Their normalized 64×64 affinity matrix supplies relationships. Each incoming canonical 768-vector obtains a 64-way source-softmax attachment; a full-input trunk also supplies a 16-vector query. The operator runs six conservative robust-flux steps on the attachment, reads 16 source-value features and decodes `[h1024,q16,r16]` to one 3D coordinate. The competing two-block attention mixer gets the same attachment, source keys/values, query and conditional relations. There is no auxiliary target or loss in this round.

Coordinates and memberships depend only on the canonical input and frozen release. The 64 named views filter the same global coordinates; the default is the highest attachment after mixing, and references belong to their top two views. Insertion appends postings without changing old outputs. This is a point-selected view API with explicit ineligibility, not an additional chart-local coordinate model. The placed-record index still depends on the declared reference-population revision. The proposal correctly leaves arbitrary rectangle selection unsupported.

The promising hypothesis is narrow: aligned source relationships may make useful, modest changes near attachment boundaries. The full trunk preserves a route around the memory's information limit. Whether the resulting views are useful is assessed against full-reference source truth rather than internal energy or balance.

## Severity-ranked objections

### R3-1 — Medium: the positive and inconclusive rules overlap; the interaction null is undefined

**Evidence.** Proposal line 98 and the recipe accept a direct contrast when its estimate is at least `.005` and its interval lower endpoint is positive. Line 106 calls an interval spanning `.005` inconclusive. For example, an estimate `.006` with interval `[.001,.011]` satisfies both descriptions. This is not an exotic statistical case; it is the usual outcome when positivity is supported more strongly than the chosen useful-effect floor. The same paragraph says that a “precise small interaction” rejects the alignment-specific advantage, without defining smallness. A precise positive interaction can simultaneously satisfy the stated positive rule.

**Why it matters.** The frozen scientific comparison is clear, but its result can receive conflicting labels after observation. Three simultaneous conditional-on-fit intervals do not themselves define equivalence or support a lower bound of `.005` when the interval extends below it.

**Minimal repair.** Write a mutually consistent decision table in both proposal and recipe. It is legitimate to retain the existing point-estimate-plus-positivity rule; label it as a positive result with a useful point estimate and distinguish it from interval evidence that the useful margin is exceeded. Alternatively, prospectively require the lower bound to exceed `.005`. State the priority/meaning of the inconclusive category. Either give the interaction a numerical practical-equivalence margin and an interval rule, or withdraw the “precise small” rejection claim and state what an upper endpoint at or below zero and an interval crossing zero mean. No new fit or stronger promotion requirement is demanded by this objection.

**Closure evidence.** A preserved response and an exact outcome table covering estimates/intervals above zero but spanning `.005`, below `.005`, crossing zero, and small positive interactions. Do not change these choices after development scores exist.

### R3-2 — Medium: reporting and scoring scope are not fully bound to the common contract

**Evidence.** Proposal line 96 and `primary.global_metrics` explicitly name only B15/B250/B2000. The frozen [comparison contract](../../comparison-contract.md) also requires 0.01%, 0.1% and 1% of the full reference population. With this exact one-million population these are **B100/B1000/B10000**; they must not be recomputed from a selected view. The inherited round-two training recipe binds roles and training semantics but does not supply these missing reporting values. Mean and p95 payload are specified as guards, while p99/max payload, inverse-budget tails and the common exact-collision diagnostic are not explicitly retained. These diagnostics matter here because a small number of overloaded views or collapsed outputs can coexist with acceptable mean/p95 guards.

There is also a concrete scope mismatch to settle before using the cost forecast: line 128 budgets roughly126 GB/model for largest-budget source-severity gathers, which corresponds to 4,096×10,000×768 FP32 values, while no B10000 report is named. The inherited metric calls for map-top-15 source-distance excess. If severity is intentionally extended to B10000 in **both** global and local modes, their candidate lists need not coincide merely because the map-distance stream is shared. Without map boundary ties, their deduplicated union can approach20,000 candidates/query, about252 GB/model or1.007 TB across four models. Complete ties can require more; a source-distance cache may reduce physical reads. The existing126 GB figure therefore cannot silently specify both a broader metric and its full two-mode cost.

**Minimal repair.** Freeze an explicit output list: recovery at `[15,100,250,1000,2000,10000]` in both global and selected-view modes, full-population fractions and clipping, mean/p95/p99/max selected payload, the already registered inverse-budget and collision summaries, and the precise candidate budget(s) for severity. The inexpensive choice is to retain the common top-15 severity definition, rather than broaden it. Reconcile its two-mode/tie-aware work with the CPU/I/O card; no extra GPU fit or new source truth is needed. Keep the existing primary R15 and mean/p95 guards unless deliberately revised. Also specify whether the lowest-populated quarter means reference memberships or default-query counts, and label such per-arm subsets descriptive rather than matched regional treatment cohorts.

**Closure evidence.** A recipe/reporting table and internally consistent scorer/I/O scope. Existing exact source/map ranks can support the additional recovery budgets without fresh reference projection. A missing feasible scoring forecast remains a future admission failure, not permission to omit required cells.

### R3-3 — Low: the claimed exact common matrix-FLOP count is 2,048 too large

**Evidence.** The trunk's five affine matrices have

`768×1024 + 1024×768 + 2×768×768 + 768×1024 = 3,538,944`

weight entries, hence **7,077,888** matrix FLOPs under the proposal's multiply-plus-add convention. The scalar receipt inserts7,079,936. Adding its other common matrix/dot terms gives **7,484,160**, rather than7,486,208. Bias additions are already counted separately. The independent parameter counts do agree:3,719,955 for O and3,726,568 for A2.

**Minimal repair and closure.** Correct the trunk/common counts in a preserved receipt and revised text. This approximately0.027% overcount is not a material feasibility objection and does not require a new numerical experiment.

## Independent mathematical audit

For fixed query attachment and gates, the energy is

`E(z)=||z−p||²/2 + Σ_(i<j) g_ij δ²(sqrt(1+((z_i−z_j)/δ)²)−1)`.

With `0≤ψ′≤1` and maximum weighted gate degree at most one,

`vᵀ(H−I)v = Σ_(i<j)g_ij ψ′_ij(v_i−v_j)² ≤2||v||²`.

Thus `I≼H≼3I`. At step1/3 the state derivative has eigenvalues in `[0,2/3]`. Its entries are nonnegative and rows sum to2/3, which also yields the claimed infinity-norm contraction. The data-forcing term remains present. Writing the update as a convex combination of the old state components and `p_i` establishes the range bound; symmetric antisymmetric edge flux establishes mass preservation. Starting at p therefore stays in the simplex in real arithmetic. Recomputing gates from evolving z would break this particular argument, but the proposal explicitly does not do that.

The displacement bound `||z^6−p||∞≤δ(1−(2/3)^6)≈.0142533` follows by summing successive contraction bounds. Consequently a second/third attachment gap exceeding twice that bound protects the top-two set. The separate p/a sensitivity calculation correctly retains the input derivative of the gates. Its use of observed query-feature change avoids claiming global continuity through the FP16 quantizer. These results do not certify final coordinate distances, hard membership at a boundary, or a useful window.

I independently differentiated a small conditional forward in which one scalar changes **both** softmax p and query-conditioned g. The tangent calculation and central difference agree within2.60×10^-11. This supplements the researcher's p/g reverse-pass checks; neither validates production checkpointing, shared K/V gradient accumulation or a CUDA backward. The finite-step residual certificate is valid for the stated contraction, and does not make six steps an equilibrium solve.

The folding distinction is also appropriate. A fixed linear diffusion gives `z=Cp`, so `zᵀV=pᵀCᵀV` can be compiled into the fixed value table. The robust flux introduces nonlinear dependence on p even with constant gates; query-conditioned gates add another dependence. The legal64-anchor witness is enough to refute a fixed linear value remix. It does not establish an advantage over every static nonlinear network, the necessity of six iterations, or that the trained decoder uses r. The proposal preserves those limitations.

### Boundary failure survives a concrete FP32 export

The clustered64-anchor construction is valid for the specified source-kernel family. Sixty-one near-coincident but distinct anchors dominate the median bandwidth; three separated anchors are exchangeable. Appropriate immutable IDs make the claimed farthest-first selection order possible. I independently built its FP32 anchors and exported A with the stated conservative margin, then used one explicitly ordered scalar FP32 flux path. Its attachment softmax was computed in FP64 and rounded to FP32; this is not complete production-path parity. Results were:

| Check | Independent result |
|---|---:|
| Maximum exported A row sum |0.9999846375532158|
| Fixed-permutation relative change κ_A |0.4398210548243594|
| Query/reference source distance |2.4528162×10^-5|
| Query top two / reference top two |`[0,1]` / `[1,2]`|
| Largest toy FP32 mass error |1.76×10^-8|

The query's default view excludes the nearby reference. The exchangeability/divided-difference argument extends this to arbitrarily close vectors in real arithmetic; finite FP32 resolution is correctly not claimed to allow arbitrarily small distinct representable inputs. Fifteen nearby reference variants yield zero eligibility regardless of how good the full-input coordinate trunk is. This is a demonstrated limitation of fixed top-two eligibility, not evidence that this corpus exhibits the failure often.

The orthogonal-complement example is stronger than a mere lossy projection observation: uniform p makes every diffusion difference zero, so O's z stays uniform **for any query-dependent gates**. The direct trunk may still distinguish coordinates. All such queries can nevertheless select the same two views. Average stored memberships are exactly2N/64; query-selected payload need not be near that average. Neither the stability proof nor64 names solves100M-record resolution.

## Relation factorial and attention fairness

The intervention is not a trivial gauge. Jointly permuting U, p, K/V, A and IDs makes each internal state equivariant and leaves the weighted readout invariant. The registered control changes A alone while leaving source anchors and attachment identities fixed. The supplied four-slot example shows an actual membership change; it is appropriately labeled an algebraic illustration rather than the64-anchor producer. The separate source-valid boundary fixture demonstrates that the nonuniform-kernel admission screen does not remove all failures.

κ_A measures a matrix perturbation, not a guaranteed functional or useful perturbation. For example, uniform p is a fixed state for every A. Large κ_A may therefore coexist with unchanged routing on some queries. The proposal does not assert otherwise. Its fixed permutation avoids selection after seeing quality, preserves edge/degree multisets and spectrum, and does not average over permutations or prove graph semantics. Since A is derived from U already available to every arm, this is an alignment/inductive-bias intervention rather than new graph-label information.

A2 is a credible strong comparator for the stated package question. It receives p, q, K/V and g, retains the complete h bypass, can learn to ignore/reverse graph bias, and uses more directed mixing and active arithmetic. Its initial z=p differs from O's initial diffused p, as explicitly disclosed. Equal source information and successful-update exposure therefore do **not** imply equal optimization trajectories, functions at initialization, FLOPs or wall time. There is no reason to require a fifth MLP fit to answer the specified O-versus-attention alignment question; an iteration-necessity or all-static-head claim would require a different comparator and is not supported here.

The paired contrasts D1, D2 and their interaction are algebraically correct. The four independently trained models define selected-view **pipeline** effects because eligibility changes. C and R/C decompose outcomes without isolating geometry causally. The full one-million-reference truth, empty-view zero rule, invalid-output rejection and prohibition on choosing the better second view preserve the denominator. A positive interaction with both direct gains supports a conditional advantage of this aligned operator package at this exposure, not seed/support robustness or semantic correctness of source affinity. The98.333% intervals are a reasonable declared simultaneous exploratory convention conditional on the fits; R3-1 concerns the labels applied to them.

## Primary-source verification

I read the primary equations, rather than relying on the track ledger alone.

| Source and checked location | What transfers, and what does not |
|---|---|
|[GRAND](https://proceedings.mlr.press/v139/chamberlain21a/chamberlain21a.pdf),§§3.1–3.3, equations1–7|The paper's normalized nonnegative diffusion supports its maximum/minimum principle and explicit weighted-mixture update under a step constraint. M3 adds fidelity and robust monotone flux on private source anchors, so its Hessian and finite-step bounds need—and receive—a separate derivation. Population-graph benchmark gains do not transfer.|
|[GraphiT](https://arxiv.org/pdf/2106.05667),§§3–4.2, equations2,3,5|Equation5 multiplies exponentiated content scores by a graph kernel before row normalization. At coefficient one, log-g bias has that multiplication identity. M3's zero-diagonal affinity/gate is not asserted to be the paper's positive-definite diffusion kernel; its diagonal self-bias is separately defined. The source's tied content Q/K and other normalization choices are not silently imported.|
|[Graphormer](https://papers.nips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf),§3.1.2, equation6|A relation-indexed scalar is added to query/key logits, with shortest-path distance as the paper's example. This supports giving the control structural information. It does not establish that two width16 blocks match all graph-transformer expressivity.|
|[Coifman–Lafon](https://www.math.ucdavis.edu/~strohmer/courses/270/diffusion_maps.pdf),§§3.1–3.4 and AppendixB|The density-removing heat limit requires the specified α-normalization and limiting manifold/kernel assumptions. Sixty-four farthest-first anchors, median bandwidth, a floor and maximum-degree normalization supply none of that guarantee. M3 correctly claims no continuum limit, spectral coordinates or Nyström extension.|

## Complete work, serving and admission audit

The four fresh fits at81,920 successful updates give327,680 updates total. There is no cost-triggered shorter prefix. The650,874-update LR horizon is preserved, so this is an exposure study rather than a converged-fit comparison. Each full update has1,638 positive and14,746 negative events; nominal per-fit totals are134,184,960 and1,207,992,320 respectively. The inherited short positive pass tails and failed-attempt consumption must remain in the actual ledger. Existing graph identities, endpoint/family exposure and realized sampler streams must still be reported; equal update counts do not mean identical data trajectories once models refresh their rank orderings.

The producer costs are substantially specified: training-only panel, deterministic tie policy, distance arithmetic, failed-preparation behavior, normalized/exported kernel, one frozen permutation, panel/FP64-copy bytes and source memory. The maximum dot-work counts for farthest-first and64-anchor kernel construction agree. Keys/values are recomputed with gradients once per training update and can be cached only after release. Parameter counts and listed frozen-state bytes agree. O's seven states plus2,016 gates require9,856 bytes per endpoint. A2's raw saved attention probabilities alone reach2GiB at32,768 endpoints; checkpointing/chunks are a credible implementation plan, not a measured peak qualification.

The card explicitly includes twelve A1M refresh projections, four final reference/query/calibration projections, all four fits, pilot/compilation, failures, source producer, index/scoring work and retained state. The4.60 GPU-hour fit envelope allows an average of only50.537 ms per successful update **before subtracting refresh time**; the prescribed1.25× variable-work allowance is further admission pressure. Matrix counts cannot certify this throughput. The0.25+4.60+0.55+0.60=6.00-hour sum is correct, with24 CPU-core hours and separate8GiB device/4GiB host/4GiB scratch/2GiB retained limits. R3-2 must bind exactly which scoring work goes into those ceilings.

The required whole-card timing, precision/canonical export, singleton/batch/order/reload parity, source-row ordinary inference, finite-backward parity and shared-memory gradients are still unqualified. The supplied CPU checks do not claim otherwise. Missing compatible full source truth or an infeasible complete forecast correctly leaves the card unadmitted. The inherited sampler/source arrays were not inspected by this review. No price or availability claim follows from their metadata bindings.

This is a six-hour **replacement** of the whole M3 allocation, or a separately selected competing depth card inside the same48-hour portfolio. It is not six extra hours, and a failed pilot is not refunded into an earlier card. Byte-identical reuse requires both information attribution and a cumulative producer ledger. There is no uncounted teacher or automatic follow-up in the submitted roster.

## Minimum useful test and ordering across rounds

Close R3-1/R3-2 in the recipe and correct R3-3. Then the smallest test of the **submitted alignment-specific claim** is the complete four-arm O/A2×true/permuted factorial at the fixed exposure, after the frozen producer screen and whole-card cost-only qualification. A two-arm O_true/A_true comparison can answer a different package question but cannot supply the interaction; it should not be presented as a completed version of this card. Do not add an extra mechanism profile or fifth fit merely to close this review.

I agree with keeping the revised R2 operator/attention/MLP screen ahead of R3 for the first scarce architecture allocation, subject to its own exposure and complete-cost admission. R1 remains a distinct graph-field auxiliary-supervision question. R3 is the most direct of these three toward point-selected source-grounded eligibility, but introduces a support prior, one-source scope and harder complete fitting/serving qualification. An explicit portfolio priority for that window question could reasonably select R3 first instead. Its strongest surviving contribution is a mathematically controlled nonlinear source-memory mechanism with an honest failure construction and a matched-information factorial—not a demonstrated better map.

The final [review manifest](round3-review-manifest.json) records exact reviewed and produced hashes. All earlier M3 reviews/closures and the shared geometry audit remain preserved.
