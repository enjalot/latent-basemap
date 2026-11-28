# M3 round 4 mathematics: a bounded coarse correction and a stronger flat baseline

October30,2026. These are new derivations, independent of the frozen R3 scientific recipe. They concern a private64-node memory and one point's forward pass. No statement concerns a graph of arriving records. Source references and the distinction from their theorems are in [sources](round4-sources.md).

## 1. State and assumptions

Use R3's64 frozen normalized source anchors U, symmetric nonnegative source affinity A with maximum weighted degree≤1, source attachment p=softmax(32Ux), and query-conditioned gates fixed throughout one forward pass. For the explicit hierarchy-aware alternatives,

`g_ij = A_ij [0.1+0.9 sigmoid(2 a_i a_j + theta chi_ij)]`,

where a_i=tanh(K_i·q/4), theta is one trainable scalar initialized0, and chi_ij indicates that i,j share a frozen coarse aggregate. This supplies the aggregate relation to the flat control as well. Gates are symmetric, have maximum degree≤1, and depend on the canonical input and frozen model at inference, not on the evolving z. Set delta=1/64 and

`psi(t)=t/sqrt(1+(t/delta)^2)`,

`E_x(z)=0.5||z-p||² + sum_(i<j) g_ij delta²[sqrt(1+((z_i-z_j)/delta)²)-1]`.

The fidelity coefficient is exactly1. Changing it or allowing a degree that grows with memory size changes the conditioning argument. The internal minimizer is an analytical reference; the finite network does not solve to convergence.

With B the oriented edge incidence matrix,

`G=grad E=z-p+B^T diag(g) psi(Bz)`,

`H=I+B^T diag(g psi'(Bz)) B`,

`psi'(t)=[1+(t/delta)^2]^(-3/2) in (0,1]`.

For every v, sum g_ij(v_i−v_j)²≤2||v||². Thus **I≤H≤3I**, uniformly over z, x, memory size and learned gate parameters as long as the degree constraint holds. This is why the present operator does not have the mesh-dependent stiffness that classically motivates multigrid.

## 2. A stronger flat step costs no additional state

Let T_eta(z)=z−eta G(z). For i, write c_ij=g_ij/sqrt(1+((z_i−z_j)/delta)²). Then

`T_eta(z)_i=(1−eta−eta sum_j c_ij)z_i + eta p_i + eta sum_j c_ij z_j`.

For 0≤eta≤1/2 every coefficient is nonnegative and they sum to1. If z,p lie in the probability simplex, component range and nonnegativity are preserved; symmetry makes sum T_eta(z)=(1−eta)sum z+eta sum p=1. The state Jacobian has off-diagonals eta g_ij psi'(z_i−z_j)≥0, nonnegative diagonal, and row sum1−eta. Therefore

`||T_eta(z)−T_eta(w)||_infinity ≤ (1−eta)||z−w||_infinity`.

At **eta=1/2**, the contraction factor is1/2. The spectral bound is the same: I−H/2 has eigenvalues in[−1/2,1/2]. This is the optimal constant gradient step for the uniform spectral interval[1,3]. Six steps give factor1/64, compared with(2/3)^6≈.08779 for R3's conservative1/3. Four half-steps already give1/16, smaller than that old six-step bound. These are bounds on internal-solution error for fixed p,g; actual finite sequences need not order their geometry or their errors identically.

This result is specific to R3's maximum gate degree≤1. It does not retroactively change R3's fixed six-step1/3 network, and does not supply a range guarantee for R2's differently normalized memory. End-to-end training at one finite depth can use its transient state. Approaching E's minimizer faster is not necessarily a better trained representation.

## 3. Frozen coarse space

From the same64 U rows, select8 seeds by farthest-first squared source distance. First seed is smallest immutable anchor ID; each later seed maximizes minimum seed distance, exact ties smaller ID. Reserve each seed for its own group. Process remaining anchors in immutable-ID order and assign each to the nearest seed whose group has fewer than8 members; ties by seed ID. This yields8 nonempty groups of8. It is a deterministic capacity-constrained greedy assignment, not an optimum, a spectral partition or a guarantee that members are source-near.

Let label(i)∈{0,…,7} and P_i,c=1/sqrt(8) if label(i)=c, zero otherwise. Then P^T P=I_8, and 1_64=P(sqrt(8)1_8). Restriction is **P^T**, not an independently learned matrix. chi_ij=[label(i)=label(j)]. The64 source-anchor names remain the served views. These8 coarse groups are internal basis functions only.

At z after two eta=1/2 fine steps, form

`r=P^T G(z)`, `C=P^T H(z) P`, `C e=r`, `d=−P e`.

C is8×8 SPD with I≤C≤3I. No full64×64 H need be stored: start C=I; each intergroup edge adds `(g psi'/8)[e_c−e_d][e_c−e_d]^T`. There are1,792 intergroup edges and224 within-group edges. A dense8×8 Cholesky and two triangular solves complete the fixed coarse solve. This is a local Galerkin Newton correction, **not a nonlinear FAS coarse problem**.

Define D=r^T C^−1 r. Then G^T d=−D≤0 and ||d||²=e^T e≤e^T C e=D. By3-smoothness,

`E(z+alpha d) ≤ E(z)−alpha D+(3/2)alpha²D`.

Also H1=1. With c=sqrt(8)1_8, Cc=c and c^T r=1^T G=sum(z−p)=0. Therefore sum d=−c^T C^−1 r=−c^T r=0. The correction preserves mass in real arithmetic.

**Mass and energy do not ensure nonnegativity.** Define

`alpha_pos=min(1, 0.99 min_(d_i<0) z_i/(−d_i))`,

with the inner minimum absent if no negative direction exists. If D=0, skip the correction. Otherwise test alpha=alpha_pos against

`E(z+alpha d) ≤ E(z)−(1/4)alpha D`.

If it fails, halve alpha once and test again. Because alpha_pos≤1, the second alpha≤1/2; the bound above guarantees Armijo at any alpha≤1/2. Thus there are **at most two energy trials**, not an unbounded search. Nonnegative z stays nonnegative, and strictly positive z remains positive. A zero at an adversely directed coordinate can force alpha=0; then the accepted correction is null and post-smoothing proceeds. After the accepted correction apply two further eta=1/2 fine steps.

A production floating-point failure of Cholesky, the final energy test, finiteness, mass or nonnegativity invalidates that output/run during qualification. No silent probability clipping, extra iterations or alternative chart fallback is specified. Since the branch and minimum are piecewise smooth, an eventual training implementation differentiates the actual selected finite path, including alpha_pos, solves and gate derivatives; branch derivatives are undefined at exact switches. There is no equilibrium/implicit-gradient substitution. These implementation paths remain unqualified.

For an accepted positive step, energy decrease is at least alpha D/4≥alpha||r||²/12. A useful correction needs both appreciable projected residual and appreciable alpha. If P^T G=0 it does nothing, despite a nonzero fine residual. No decomposition/approximation property relating this8-space to errors left by the smoother has been established.

## 4. Why unrestricted learned transfers lose the guarantee

With independently learned restriction R and prolongation P, solving `(RHP)e=−RG` need not give a descent direction. Take H=I_2, z−p=(1,1), P=(1,0)^T and R=(−1,2). Then RHP=−1, RG=1, e=1, d=(1,0). The original quadratic energy is1; after correction it is2.5. An exact coarse solve increased the fine energy.

Even tying R=P^T is insufficient for every present claim. Loss of column rank makes C singular; loss of the constant direction removes mass preservation; loss of orthonormal columns changes the eigenvalue bounds used in the two-trial rule. A learned SPD reparameterization and mass-constrained correction could repair some properties, but that would be another mechanism. Gates recomputed from z also introduce derivatives absent from H above and can destroy convexity or the stated Lipschitz bound. Our candidate therefore freezes P and gates within each pass.

## 5. A source-valid failure of balanced aggregation

Take U_0=e_0 and U_i=sqrt(.99)e_1+.1e_(i+1), i=1,…,63, embedded in768 dimensions. This family has median pairwise squared distance.02. The ordinary R3 floor/median/degree kernel is legal; set W_key=0 and theta=0, giving g=.55A. The balanced source procedure selects seeds0,…,7. Capacity forces the final seven clustered nodes into the group containing isolated node0.

Choose the unit query proportional to `−.2e_0+.8e_1+.5e_58`. Its strongest same-group clustered anchor is57. The [scalar fixture](round4_cpu_check.py) computes the actual softmax, two fine steps and Galerkin correction. In its real-arithmetic FP64 approximation:

- isolated attachment is6.59×10^−17; after two fine steps it is7.38×10^−10;
- the coarse direction there is−1.61993×10^−4;
- the full correction lowers energy from.000392767760 to.000392596559 but creates a negative component;
- the positivity cap is only4.50717×10^−6, so the accepted correction is almost inert.

After two post-steps the coarse candidate's L2 error to the100-step analytical reference is≈.0004992244. Four flat half-steps give≈.0004992246; six give≈.0001219827; seven give≈.0000602931. The reference is not a trained target or corpus result. The construction proves that balanced source groups and valid coarse energy descent can provide essentially no useful correction, even while consuming extra work. It does not prove typical-corpus inferiority.

The stored source family is evaluated in FP64, not the full production FP32 export/softmax path. Its strict negative direction has ample margin, but floating-point parity remains a future implementation question. A candidate panel repeating the64 vectors under distinct IDs and a suitable immutable order can realize the source anchors; no new graph dataset is required. The R3 kernel-permutation admission screen is not part of this analysis, whose primary question is coarse correction rather than aligned/permuted relations.

## 6. What folds and what remains

For a fixed linear system Hz=p, fixed smoothers, P, restriction and fixed linear coarse solve, any fixed V-cycle from z0=0 is a linear map z=Cp. From a fixed linear initialization z0=Jp it is still linear. Thus `z^T V=p^T C^T V`: compile the entire fixed cycle into the source-value table. At64 nodes, computing/storing C is bounded; a multilevel parameterization can still change training regularization, but does not require those linear stages at serving. Affine terms can be folded with an added constant feature.

This does not collapse a stack of linear blocks separated by nonlinear activations into one linear table. Nor does it fold the present candidate: g(x), psi'(Bz), C(z,x), the solve, positivity cap and Armijo choice depend on the input/state. Fixed P/chi and edge topology can be compiled into index tables, and eta g can be cached within one point's pass. C cannot be pre-factorized once per release. A learned neural approximation to the entire input-conditioned solve would be a different, explicitly costed compilation study.

One bounded candidate has been derived, but a new GPU tranche is not justified by the analysis. The current private operator already has condition number≤3; the cheaper stronger flat step is valid; the coarse space lacks an approximation guarantee; and a concrete positivity bottleneck can erase its benefit. A future hierarchy would need evidence of residual components captured by its coarse space and a positive-step distribution that makes the correction worthwhile, followed by geometry and complete-work comparison. None follows from a PDE multigrid result.
