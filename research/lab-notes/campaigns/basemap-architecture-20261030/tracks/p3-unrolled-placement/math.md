# P3 mathematics: finite learned geometric corrections

Status: original round 1 derivation, 2026-10-30. No corpus fit has been run. Symbols and costs match `round1-proposal.md`; primary references are in `sources.md`.

## 1. The proposed finite map

Let x be a canonical 768-vector. A small trunk produces h0(x) in R^32. A frozen matrix A in R^(64×768) and offset a define q(x)=sigmoid(Ax+a). These are coarse source-space probes, not record IDs or retrieved neighbors. Define

    y0(x) = W_y h0(x) + C q(x) + b_y,
    c(x) = [h0(x); y0(x)] in R^D, D=32+d, d in {2,3}.

The direct probe skip C is included in every matched control. It bypasses the existing final-ReLU failure path, but is no guarantee of injectivity. No activation follows the display readout.

For each x, define a conditional energy on the *single point's* internal state s=[h;y]:

\[
 E_x(s)=\frac\mu2\|s-c(x)\|^2+
 \sum_{j=1}^J w_j(x)\{\phi_\tau(v_j^Ts+b_j)-q_j(x)(v_j^Ts+b_j)\},
 \qquad \phi_\tau(u)=\tau\log(1+e^{u/\tau}). \tag{1}
\]

Minimal version: J=64, w_j=1, mu=tau=1. V has rows v_j and spectral norm at most 2. The learned offsets b have shape J. The ambitious version has J=128, h in R^64 and w(x)=sigmoid(H h0+b_w), held constant during a point's recurrence. Convexity is required in s, not jointly in (x,s).

The model *is* the finite recurrence, not the exact energy minimizer:

\[
 s^0=c(x),\quad s^{t+1}=s^t-\alpha_t\nabla_s E_x(s^t),\quad t=0,\dots,K-1;
 \quad f_\theta(x)=P_y s^K. \tag{2}
\]

K=4 in the minimal version; K=8 in the ambitious root. A learned alpha_t is constrained to [1/(2L),1/L]. For the minimal constants L=2, alpha lies in [1/4,1/2]. All parameters and the operation count freeze at release. Training differentiates through these K explicit steps.

This is a geometry-informed parameterization: the current lifted state predicts source-space probe preferences, and their residual changes both its hidden and display coordinates. For y, the corrective term is V_y^T(w*(p-q)), with p=sigmoid((V_h h+V_y y+b)/tau). Hidden coordinates therefore affect the display update at every step. If the learned V_y becomes zero, or h absorbs all residuals without changing useful y relations, the proposed mechanism has failed even if the energy is solved accurately.

One construction of A uses J pairs of training-only source centroids a_j^+, a_j^-:

\[
 q_j(x)=\sigma\left(\frac{\|x-a_j^-\|^2-\|x-a_j^+\|^2}{\tau_x}\right)
 =\sigma\left(\frac{2(a_j^+-a_j^-)^Tx+\|a_j^-\|^2-\|a_j^+\|^2}{\tau_x}\right). \tag{3}
\]

Store the resulting A,a only. q indicates relative coarse placement toward two source regions. This is an exhaustive fixed linear layer over 64 or 128 virtual probes, O(J*768), independent of corpus size. The first experiment instead permits deterministic fixed orthonormal source directions, calibrated on training-only scale statistics, to avoid paying for a new centroid optimization. Those two key constructions are different interventions; do not switch after seeing quality. Neither construction guarantees sufficient neighborhood information.

## 2. Convexity, descent and truncation error

Put u=Vs+b and p=sigmoid(u/tau). Direct differentiation gives

\[
 g_x(s)=\mu(s-c)+V^T[w\odot(p-q)], \tag{4}
\]
\[
 H_x(s)=\mu I+\frac1\tau V^T\operatorname{diag}(w_jp_j(1-p_j))V. \tag{5}
\]

For mu>0, tau>0 and 0<=w_j<=1,

\[
 \mu I\preceq H_x(s)\preceq L I,
 \qquad L=\mu+\|V\|_2^2/(4\tau). \tag{6}
\]

Thus E is coercive and strongly convex, with one minimizer s*(x). The sigmoid losses are nonnegative for q in [0,1], and the quadratic term supplies coercivity. Equation (6) is a global bound, independent of the corpus, batch and q. A Frobenius bound can safely replace the spectral bound but is usually more conservative. A few power iterations without a certified upper bound do **not** establish (6); use an exact small-matrix spectral normalization or a guaranteed norm bound in the registered implementation.

For 0<alpha_t<=1/L, standard descent and the integrated Hessian imply

\[
 E_x(s^{t+1})\le E_x(s^t)-\alpha_t(1-\alpha_tL/2)\|g_x(s^t)\|^2,
\]
\[
 \|s^K-s^*\|\le\prod_{t=0}^{K-1}(1-\alpha_t\mu)\|c-s^*\|. \tag{7}
\]

For alpha=1/2, mu=1, L=2 and K=4 this is 1/16 of the initial error. With learned alpha in [1/4,1/2], the uniform worst case is (3/4)^4≈0.316. These are **energy-solution** guarantees, not source-recall guarantees. Outer training can choose an energy whose minimizer is a poor map. Strong contraction can also force corrections to be too small or too smooth to improve difficult neighborhoods.

The conditional weight w(x) does not violate convexity because it is fixed throughout the internal solve. Recomputing w from s at every step changes (4) and invalidates the stated proof unless its derivative is included and a new convexity argument is supplied.

An optional learned diagonal positive preconditioner P, constant during the recurrence, gives s+=s-alpha P g. If p_min I<=P<=p_max I, work in P^(-1/2)s coordinates. The Hessian bounds become mu*p_min and L*p_max. Choosing alpha<=1/(L*p_max) gives contraction in the P^-1 norm with factor at most 1-alpha*mu*p_min. This permits a learned step geometry while preserving descent, but supplies no theorem that learning P accelerates convergence. For p_min=.5, p_max=2, L=2 and alpha=.25 the worst-case factor is .875, quite slow. The ambitious model must earn its preconditioner empirically.

## 3. Source objective versus internal energy

The outer scientific target remains direct source relationships on the registered training support:

\[
 \mathcal L=\mathbb E_{(i,j)\sim S}\ell_d(y_i^K,y_j^K;p_{ij})
 +\lambda_h\mathbb E_{(i,j)\sim S}\ell_h(h_i^K,h_j^K;p_{ij}). \tag{8}
\]

S is the existing qualified positive/negative pair sampler, and ell_d is its pinned source-graph BCE kernel. All architecture controls receive the same auxiliary hidden loss, probes and unique supervised rows. A hidden-dimensional d−1 t-SNE kernel is a separate target intervention, not silently bundled into an architecture win. The existing fitted-window diagnostic makes this alternative worth studying; it does not establish a neural unseen result.

There is no collection of independently fitted local coordinate targets to average. The equations define one field in one frame, trained from source relations. This removes the *specific* contradiction in independently aligned teacher coordinates, but does not make the source relationships jointly embeddable in low dimension. Probe targets themselves are compatible as a function of x; their representation by V,s can still be approximate or unhelpful.

For a fixed model, E decreases with t. Neither ell_d nor B15 must decrease with E. Report all three curves separately. Small final optimality residual plus bad final source quality is an explicit surrogate-mismatch result.

## 4. Derivatives and implicit alternatives

Unrolled differentiation computes the derivative of the actual released finite map. If F_t(s,x)=s-alpha_t*g_x(s), then

\[
 \partial_xs^{t+1}=(I-\alpha_tH_x(s^t))\partial_xs^t
 -\alpha_t\,\partial_xg_x(s^t)\big|_{s\;fixed}. \tag{9}
\]

For minimal fixed V,w, the input-forcing term is alpha_t*(mu*partial_x c+V^T partial_x q). The initial-state derivative contracts, but input is reinjected at every step. This avoids equating contraction with loss of *all* input dependence. It also explains why removing input injection can produce a trivial attractor.

For a true equilibrium, the implicit function theorem instead gives

\[
 \partial_\theta s^*=-H_x(s^*)^{-1}\partial_\theta g_x(s^*)\big|_{s\;fixed}. \tag{10}
\]

Solve H^T u=partial_s L and form -u^T partial_theta g, rather than explicitly inverting H. Strong convexity bounds ||H^-1||<=1/mu. For our small D, a dense diagnostic Cholesky solve costs O(D^3), and Hessian formation costs O(J D^2); this is real per-point work. Hessian-vector iterations cost O(JD) each but require counted iterations.

If r=||g_x(s_hat)||, then ||s_hat-s*||<=r/mu. This alone is not a bound on the *gradient* discrepancy between implicit and unrolled training: that also depends on the regularity of Hessian and mixed derivatives and, fundamentally, the two objectives are different at finite K. Use exact finite unrolling initially. A fixed-point residual audit can justify a later implicit-training investigation; it cannot retroactively turn a truncated map into an exact equilibrium.

DEQ's memory saving concerns storing a trajectory, not free inference. A tolerance-based solver can take different amounts of work for different points. If a global batch residual chooses when to stop, a point can acquire different coordinates in different batches. Per-point masked stopping avoids that particular coupling, but changes the contract and implementation burden. The proposed map has exactly K steps, no early stopping, no stored previous solution and no warm start from other points.

## 5. Stability is not identifiability, utility, or insertion consistency

If g_x is B-Lipschitz in x at fixed s, strong monotonicity gives ||s*(x)-s*(x')||<=B||x-x'||/mu. This is continuity, not a lower separation bound. Distinct inputs may map to the same output. Taking small mu to allow large corrections worsens both this sensitivity bound and the conditioning of the implicit gradient.

Final pairwise source losses have rigid-frame symmetries. Transforming all display coordinates and corresponding V_y/readout parameters by a common rotation or translation can describe the same geometry. They do not identify a universal orientation. Freeze the learned frame and preprocessing once; alignment for scientific comparisons is fitted on its separately allowed role. Version changes may move old points and are not covered by within-version persistence.

The real-arithmetic recurrence is pointwise. It is unaffected by insertion order, reference population, or grouping of query records. Exact floating-point parity additionally requires the existing canonical inference qualification. BLAS/GPU kernels can change accumulation with batch shape. Fixed-depth dynamics alone do not prove byte identity. The proposed serving implementation must use the qualified canonical row/block arithmetic and test singleton, mixed, reordered and reloaded paths. No batch normalization, test-time dropout, batch statistics or cross-query attention is allowed.

## 6. Explicit failure constructions

### 6.1 A stable solver cannot recover distinctions discarded by its moments

For w=1, q enters (4) only through V^T q. If q1-q2 lies in ker(V^T), and c(x1)=c(x2), all K states and the exact equilibrium are identical. With the direct skip Cq, choose the difference in ker([V^T; C]) and let the learned trunk collide on the two inputs. J=64>D+d=38 in the 3D minimal model, so such nonzero differences necessarily exist. Take q0=(.5,...,.5) and q±=q0±epsilon*delta to keep both inside (0,1). The probes differ, yet the whole model can collide. This is a counterexample to any claim that the source skip, hidden width or stable solve guarantees separation.

Input-dependent w in the ambitious model makes this particular sufficient statistic depend on x and can break this construction, but can still be constant on an adverse population. It does not prove injectivity. A simple static network of [h0,q] could learn every useful correction without any optimization semantics.

### 6.2 Strong monotonicity does not justify naive recurrent iteration

Let g(s)=M s-b, with M=[[1,-5],[5,1]]. Its symmetric part is I, so the root is unique and the operator is 1-strongly monotone. But unit-step explicit descent has update I-M with operator norm 5 and diverges. The elementary bound requires alpha<2/26. This is why copying monDEQ's weight parameterization and using four ordinary residual steps is not sufficient. Appropriate splitting or step bounds matter; see Winston–Kolter §3.4.

### 6.3 Nonconvex geometric forces have a branch problem

E_x(y)=(y^2-1)^2/4-x*y has two equally good minima at x=0. Starting y0=0, gradient descent stays at the unstable stationary point when x=0. Infinitesimal changes of initialization or x can select opposite wells. A learned nonconvex repulsive layout energy may capture richer placement, but then our unique-equilibrium and global-contraction claims disappear. Adding a frozen router and named chart can expose a branch as a contract; it cannot silently average incompatible wells.

### 6.4 Output geometry still forbids some source neighborhoods

Take a source center 0 and m orthogonal unit vectors in R^m. Every leaf's unique nearest neighbor is the center. In a 2D image with m=7 leaves, some two leaf directions differ by less than 60 degrees. If their radii are r<=R, their squared separation is r^2+R^2-2rR*cos(theta)<R^2. The farther leaf is then closer to the other leaf than to the center, a contradiction. For 3D a looser elementary bound suffices: strict nearest-center relations require normalized leaf directions separated by more than unit distance; disjoint radius-.5 balls around them fit inside a radius-1.5 ball, hence m<=27. A 28-leaf source star is impossible in 3D. This is a B1 construction, not a quantitative theorem about the observed B15 values. It applies regardless of hidden dimension or solver accuracy.

### 6.5 Increasing population changes competition without changing the map

Even if s^K is an accurate function of x, K and the fixed virtual probes contain no information about newly added records. More references can occupy the same low-dimensional region and push old source neighbors beyond a fixed B. The architecture cannot dynamically repel those arrivals while retaining its F contract. An A chart can reduce competing eligibility, but recovery is capped by full-source coverage C, and must report both excluded and eligible-but-missed mass.

## 7. Synthetic audit

`cpu_sketch.py` verifies (4) by finite differences, Hessian bounds, finite-step descent, a contraction bound, row/order invariance under one row kernel, a null-moment collision and the skew counterexample. `cpu-sketch-results.json` records output and resource use. It is a <1-second single-thread NumPy calculation, not training, corpus evaluation, or production inference qualification. These checks support the algebra only.
