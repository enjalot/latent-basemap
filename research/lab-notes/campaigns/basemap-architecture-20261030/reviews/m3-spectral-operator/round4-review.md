# M3 round 4 independent review

**Accept the analysis and its decision to defer hierarchy fits.** The half-step result is valid, the Galerkin correction has the stated mass/descent/positivity safeguard, and the source-valid example exposes a real failure of balanced aggregation. No GPU fit or production readiness follows. One low-priority clarification, R4-1 below, strengthens the scope of the proof without changing the actual algorithm or decision.

Reviewed October30,2026: frozen [proposal](../../tracks/m3-spectral-operator/round4-proposal.md), [math](../../tracks/m3-spectral-operator/round4-math.md), [sources](../../tracks/m3-spectral-operator/round4-sources.md), recipe, scalar fixture/receipt and manifest. The [review manifest](round4-review-manifest.json) binds exact hashes. No developing peer R4 draft, corpus, model or protected outcome was read; no accelerator, new graph, runtime or queue operation occurred.

## R4-1 — Low, nonblocking clarification: orthonormality is stronger than the two-trial safeguard needs

Math§4 lists loss of orthonormal columns among changes to the eigenvalue bounds used for the two-trial rule. The stated bounds `I≼C≼3I` indeed use orthonormal P. However, for **any full-column-rank P with tied restriction Pᵀ**, `C=PᵀHP`, `e=C⁻¹r` and `d=−Pe` give

`D=rᵀC⁻¹r=eᵀCe=dᵀHd≥||d||²`.

Consequently `Gᵀd=−D` and the same3-smoothness/Armijo proof hold without orthonormality. A mere invertible change of coarse basis cannot change d. The condition number of the small coefficient system can worsen, while the exact correction and theoretical two-trial acceptance remain unchanged. Full column rank, a correctly tied SPD solve, the appropriate constant direction for mass, and a positivity cap remain substantive conditions.

**Minimal repair:** clarify that orthonormality supplies the convenient C spectral/conditioning bound, rather than suggesting it is necessary for descent or two-trial acceptance. Preserve the selected balanced P and all prior recipes. This is not a mathematical blocker or a reason for an extra experiment. The researcher has been sent the derivation directly and can respond in a preserved clarification.

## Half-step proof checked independently

For fixed p and gates, `H=I+Bᵀdiag(g ψ′)B`, with `0≤ψ′≤1` and maximum gate degree≤1, gives `I≼H≼3I`. At η=1/2 the Jacobian has nonnegative entries: its diagonal is `(1−Σ_j g_ij ψ′_ij)/2≥0`, off-diagonals are `g_ij ψ′_ij/2`, and every row sums to1/2. Thus the infinity-norm contraction factor is1/2. The symmetric Jacobian may have negative eigenvalues; its spectrum in[−1/2,1/2] is consistent with nonnegative matrix entries and gives the same Euclidean contraction.

The state update coefficients are `(1−Σc_ij)/2`,1/2 for p, and `c_ij/2` for neighbors. They are nonnegative and sum to one. Symmetric flux preserves total mass, hence simplex feasibility. Starting from p preserves its component range through flat steps. The coarse correction preserves simplex feasibility with the cap, but is not claimed to preserve the original component range. Six half-steps have worst-case fixed-energy error factor1/64; four have1/16. This is a better bound than six one-third steps, not a guarantee of better trained coordinates or even a pointwise ordering of finite errors. R3's frozen six-step1/3 model remains unchanged.

The fidelity term and degree cap keep condition number≤3 independently of memory size. This removes the usual mesh-dependent stiffness motivation for multigrid in this particular energy. It does not reject all possible multiscale priors or a deliberately different energy.

## Galerkin correction and safeguards

The eight disjoint normalized indicator columns satisfy `PᵀP=I` and contain the constant vector. Intergroup edges contribute the stated `(gψ′/8)(e_c−e_d)(e_c−e_d)ᵀ`; the224 within-group edges vanish under restriction, leaving1,792 cross-group edges. Thus `C=PᵀHP` is SPD with eigenvalues in[1,3]. The solve produces `Gᵀd=−D` and `||d||²≤D`.

Let c satisfy Pc=1. Since H1=1, the selected orthonormal basis gives Cc=c. For a unit-mass state, `cᵀr=1ᵀG=0`, so `1ᵀd=0`. The positivity cap guarantees nonnegativity and retains strict positivity when the input state is strictly positive. By3-smoothness,

`E(z+αd)≤E(z)−αD+(3/2)α²D≤E(z)−αD/4`

for α≤1/2. The first trial starts at α≤1, so at most one halving suffices in real arithmetic. A zero feasible step is correctly treated as null. The derivative is that of the actual finite solve/min/branch path, with switching surfaces nondifferentiable; an implicit equilibrium gradient would change the specified computation. Exact FP32 checks, floating tolerances, shared-cache gradients and training-memory behavior remain unqualified rather than being inferred from this proof.

Independently learned oblique transfers genuinely lack this descent argument. The supplied H=I, P=(1,0)ᵀ, R=(−1,2) example raises quadratic energy from1 to2.5 after an exact coarse solve. It is a valid counterexample to a generic learned-transfer guarantee, not to properly tied Galerkin correction.

## Source-valid positivity witness and replay

The source family is legal: one isolated unit anchor and63 distinct clustered unit anchors have median squared distance.02, because1,953 of2,016 pairs lie inside the cluster. With a suitable immutable order, farthest-first selects seeds0,…,7. Reserving those seeds and filling the seven nearby groups first leaves nodes57,…,63 assigned to the isolated seed's group. This realizes the declared producer rather than assuming an arbitrary partition.

The unit query favors clustered anchor57 while giving the isolated slot almost zero mass. The gate choice W_key=0, theta=0 is legal and yields.55A. After two half-steps, the isolated component is about7.37505×10^-10, while the coarse direction there is−1.61993×10^-4. The unrestricted correction lowers E but leaves the simplex. Positivity limits α to4.50717×10^-6; the guarded candidate then performs almost like four flat steps and is much less accurate internally than F7 in this fixture.

I read and replayed the frozen scalar code, then independently solved its8×8 system by pivoted Gauss–Jordan elimination rather than the fixture's Cholesky routine. Direction, mass cancellation, positivity cap and Armijo acceptance agree; exact values are in [the check receipt](round4-review-checks.json). This is a standard-library, one-worker, nice19,384MiB-capped synthetic check. The source family and kernel are FP64 approximations with the conservative margin, not a complete FP32 export/training path; the submission discloses that distinction. The100-step reference is a near-equilibrium numerical reference, not a teacher or source-quality target. The construction refutes guaranteed acceleration from balanced source aggregation and energy descent; it does not establish typical-corpus inferiority.

## Primary-source audit

[MgNO](https://arxiv.org/html/2310.19809v3),§4.1 equations6–9, describes the elliptic discretization, residual restriction and fixed multigrid linear operator behind its energy-norm approximation. Section4.2 equation10 explicitly places GELU between multigrid linear blocks. The submission correctly folds a **fixed linear cycle plus value readout**, not the complete nonlinear MgNO network, and does not transplant its elliptic approximation guarantee to source anchors.

[Bueler–Farrell FASCD](https://arxiv.org/pdf/2308.06888), Example5.1, exhibits inadmissible fine prolongation or an empty coarse constraint set under naive transfers. Lemmas5.2/5.4 and the ensuing discussion establish the relevant defect-constraint inclusions. M3's single local Galerkin Newton correction is not this FAS method; its mass constraint and two-trial safeguard require its own proof. The ledger keeps that distinction and scopes the reported convergence to the source examples.

[Xu's primary publisher abstract](https://epubs.siam.org/doi/10.1137/1034116) supports the stated SPD subspace-correction framework and dependence on decomposition/subspace solvers. I did not independently verify a full-paper numbered theorem, and neither does the submission claim to borrow one. No mathematical constant in this candidate rests on inaccessible source text.

## Controls, complete work and decision

F7 receives the same source anchors, relation matrix, grouping/chi, attachment, trunk/query, source keys/values, hierarchy-aware gates and decoder. It performs seven fine half-steps. This matches C's **maximum edge-pass count**, not arithmetic or time: C also assembles and solves a system, evaluates energy, caps its direction and branches. The proposal explicitly acknowledges that difference. Giving A2 the shared gate and four learned chi logit coefficients makes it a credible stronger-information-use alternative; initial functions and optimization trajectories are not asserted equal. The counts3,719,956 for C/F7 and3,726,573 for A2 follow from the repaired R3 counts plus1 and5 respectively.

I checked the main primitive sums:1,792 cross edges, C's139,526-operation envelope, F7's116,256 operations, the204 Cholesky dot operations/28 divisions/8 square roots and128 triangular-solve operations/16 divisions. The edge/transcendental accounting is explicit and does not price memory traffic or backward as free. The producer adds only grouping over the same64 anchors, with distance-table reuse or reconstruction charged. State/index/source exposure, per-point factorization and unqualified training activations are disclosed. Fixed P can be compiled into indices; the input/state-dependent coarse Hessian cannot be prefactored once per release.

The selected D0 card has **zero GPU-stage hours and zero fits**, at most one CPU-core minute,384MiB address space,16MiB scratch and1MiB retained output. The selected action is complete mathematical/synthetic analysis. There is no missing mandatory trained comparator for this action, no automatic three-arm continuation and no extra tranche beyond48 hours. A future trained hierarchy comparison would need its own complete card and actual C/F7/A2 or a clearly narrower question. Internal energy alone would still not establish better source recovery or system utility.

**Recommendation:** retain the half-step result and guarded candidate, close R4-1 as a scope clarification, and defer hierarchy fits. R2 remains the first generic finite-computation question subject to its own cost/exposure admission; R3 is the source-window alternative; R1 remains auxiliary supervision. Revisiting multilevel computation requires an actual reason that its coarse residual capture and feasible corrections can beat the stronger flat path at full cost. This is an informative research outcome, not a family rejection.
