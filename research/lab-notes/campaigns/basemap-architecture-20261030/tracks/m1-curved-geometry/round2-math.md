# M1 round 2: metric fields, path features and what can actually be claimed

These are derivations for a proposed bounded operator, not corpus measurements. The primary-source reading boundaries are in [round2-sources.md](round2-sources.md). The finite three-node operator is the deployed mathematical function; continuous integrals below explain its interpretation and limitations.

## 1. A positive tensor with cheap actions

The common frozen producer emits a code \(u\in\mathbb R^{32}\). Set
\[
z={u\over\sqrt{1+\|u\|^2/16}},\qquad \|z\|<4.
\]
This smooth cap has radial derivative \((1+\|u\|^2/16)^{-3/2}\) and transverse derivative \((1+\|u\|^2/16)^{-1/2}\). It is injective in exact arithmetic, but compresses large radii and can create floating-point collisions. The cap is common to every operator arm; it does not improve the existing root coordinates.

An MLP \(32\to64\to256\), with SiLU hidden activation, emits \(R(z)\in\mathbb R^{32\times8}\). Define
\[
B={R\over\sqrt{1+\|R\|_F^2}},\quad
A=I+BB^\top,\quad G=A^\top A=A^2.
\]
Then
\[
1\le\lambda_i(A)<2,\quad \operatorname{tr}(A-I)<1,\quad
I\preceq G\prec4I.
\]
At most eight directions depart from the identity at a point. This is a restricted spatial metric family, not an arbitrary tensor field. Its anisotropic orientation may vary with \(z\). Relative directions can be compressed compared with one another, but no local eigenvalue is below the base Euclidean metric.

Compute actions without forming either 32×32 matrix:
\[
A(z)v=v+{R(z)[R(z)^\top v]\over1+\|R(z)\|_F^2}.
\]
This uses two rank-eight products and a scalar norm. Smooth positive definiteness removes the singular-metric failure mode; it does not bound derivatives of the neural field or ensure faithful source neighborhoods.

The tensor really does define Riemannian lengths
\[
L_G(\gamma)=\int\sqrt{\dot\gamma^\top G(\gamma)\dot\gamma}\,dt,
\quad d_G(p,z)=\inf_{\gamma:p\to z}L_G(\gamma).
\]
Uniform bounds imply \(\|p-z\|\le d_G(p,z)\le2\|p-z\|\), and completeness on all of \(\mathbb R^{32}\). Geodesics obey
\[
G_{ab}\ddot\gamma^b+
\partial_cG_{ab}\dot\gamma^c\dot\gamma^b
-\tfrac12\partial_aG_{bc}\dot\gamma^b\dot\gamma^c=0.
\]
Equivalently, \(\ddot\gamma^a+\Gamma^a_{bc}\dot\gamma^b\dot\gamma^c=0\), with the usual full Christoffel expression. A geodesic boundary-value solve needs field derivatives, inverse-metric actions and repeated path updates. None is in the proposed inference path. The bounds on \(d_G\) do not turn a chosen-path score into a geodesic distance.

## 2. The actual finite routing and chart operators

Let \(\delta=z-p\). Use Gauss–Legendre nodes and weights on [0,1]:
\[
t_\ell=\left\{\frac{1-\sqrt{3/5}}2,\frac12,
\frac{1+\sqrt{3/5}}2\right\},\qquad
w_\ell=\{5/18,4/9,5/18\}.
\]
For \(u_\ell=p+t_\ell\delta\), let \(a_\ell=A(u_\ell)\delta\). Define
\[
s_3(p,z)=\sum_\ell w_\ell\|a_\ell\|^2,\qquad
\psi_p(z)=\sum_\ell w_\ell a_\ell .
\]
Routing orders \(s_3\); its square root \(D_3\) is used only for readable distance units and margin bounds. The chart decoder receives \(\psi_p(z)\). Both are exact finite functions. Do not name either one a Riemannian logarithm or geodesic distance.

Symmetric nodes give \(s_3(p,z)=s_3(z,p)\) and \(\psi_p(z)=-\psi_z(p)\), up to arithmetic. Positive weights give
\[
\|\delta\|^2\le s_3\le4\|\delta\|^2,\quad
\delta^\top\psi_p(z)\ge\|\delta\|^2,\quad
\|\psi_p(z)\|\le2\|\delta\|.
\]
The last two statements prevent collapse of a point into its own prototype. They do not prevent two other points mapping to the same feature. There is also the exact variance identity
\[
s_3-\|\psi_p(z)\|^2
=\sum_\ell w_\ell\|a_\ell-\psi_p(z)\|^2\ge0.
\]
This gap measures variation of the transformed displacement along the sampled segment. It is not a curvature estimator, source-loss bound, or proof that either quantity gives better neighbors.

The continuous energy \(E_{\rm seg}=\int\|A(p+t\delta)\delta\|^2dt\) bounds squared straight-path length from above by Cauchy–Schwarz. Its square root can violate the triangle inequality because each pair is constrained to its own direct segment. Finite quadrature introduces a separate approximation; \(s_3\) need not bound either true length or \(d_G^2\).

Three-node quadrature is exact for scalar polynomials through degree five. If \(A\) has bounded sixth derivatives on the segment, the feature approximation error is \(O(\|\delta\|^7)\); the constant involves those derivatives, which this network does not uniformly control. Compare three versus nine fixed Gauss–Legendre nodes on a bounded training-only panel as an interpretation diagnostic. The production rule stays three nodes; adaptive quadrature would change both cost and the released function.

## 3. Integrability and the difference between a tensor and coordinates

The rows of \(A\) form a coframe \(\alpha^a=A_{ai}\,dz_i\). On a simply connected star-shaped domain, a continuously differentiable coframe is the Jacobian \(J_f=A\) of a global map if every row is closed:
\[
\partial_j A_{ai}=\partial_i A_{aj}.
\]
This is an integrability condition, not a consequence of positive definiteness. For the continuous straight-segment feature
\[
\bar\psi_p(z)=\int_0^1A(p+t\delta)\delta\,dt
\]
differentiate with respect to \(z_b\), and integrate the derivative of \(tA_{ab}(p+t\delta)\). The result is
\[
\partial_b\bar\psi^a_p(z)
=A_{ab}(z)+
\int_0^1t\,[\partial_b A_{ak}-\partial_k A_{ab}](p+t\delta)\,\delta_k\,dt.
\]
Thus \(J_{\bar\psi}=A\) when the coframe is integrable. Otherwise the chart map has a curl-dependent correction, and its actual pullback metric is \(J_{\bar\psi}^\top J_{\bar\psi}\), not the proposed \(G\). Integrability of this chosen coframe is sufficient for flat coordinates. Its failure alone does not prove that \(G\) has nonzero intrinsic curvature: a different orthogonal frame might be integrable.

For the finite operator the exact directional Jacobian is
\[
D\psi_p(z)[h]=\sum_\ell w_\ell\{A(u_\ell)h+
t_\ell\,DA(u_\ell)[h]\delta\}.
\]
At the prototype, \(J_{\psi_p}(p)=A(p)\). Away from it, the derivative term can rotate, expand or reverse directions. A useful sufficient local condition follows if
\(\|DA(u)[h]\|_{\rm op}\le L_A\|h\|\). Because \(\sum w_\ell t_\ell=1/2\),
\[
\|J_{\psi_p}(z)-A(p)\|_{\rm op}\le L_A\|z-p\|.
\]
On a convex radius-\(\rho\) ball, if \(L_A\rho<\lambda_{\min}(A(p))\), integrating this derivative bound gives
\[
(\lambda_{\min}(A(p))-L_A\rho)\|z-v\|
\le\|\psi_p(z)-\psi_p(v)\|
\le(\lambda_{\max}(A(p))+L_A\rho)\|z-v\|.
\]
This proves injectivity on that ball. It is a sufficient condition and can be extremely conservative. No empirical sample of small singular values certifies the whole ball. For the continuous form, a bound \(C\) on the row-curl contraction gives \(\|J_{\bar\psi}-A(z)\|\le C\|\delta\|/2\); this is a different, potentially sharper condition.

The map \(R\mapsto R/\sqrt{1+\|R\|_F^2}\) has Lipschitz constant at most one. Consequently \(L_A\le2L_R\), and one conservative network bound is
\[
L_A\le2.2\|W_2\|_{\rm op}\|W_1\|_{\rm op}.
\]
The factor 1.1 bounds the SiLU derivative. Frobenius norms give an easily computed valid upper bound when operator norms are inconvenient. Weight decay does not guarantee this bound is small enough for any chart. Report how much payload/source15 mass satisfies the sufficient certificate; do not alter membership or silently fall back when it fails.

## 4. Routing stability without a triangle-inequality fiction

Differentiating the finite score gives
\[
Ds_3[h]=2\sum_\ell w_\ell
\langle a_\ell,A(u_\ell)h+t_\ell DA(u_\ell)[h]\delta\rangle.
\]
Regarding \(D_3\) as the norm of the stacked vectors \(\sqrt{w_\ell}a_\ell\), the norm Lipschitz inequality and \(\sum w_\ell t_\ell^2=1/3\) give
\[
L_{D_3}\le2+L_A\|\delta\|/\sqrt3
\le2+8L_A/\sqrt3
\]
on the radius-four code ball. This argument remains meaningful at \(\delta=0\), where the norm is not classically differentiable. Training uses smooth \(s_3\), not the square root.

If every prototype score in these square-root units moves by at most \(\epsilon\), top-one routing is fixed when \(2\epsilon<D_{(2)}-D_{(1)}\). A latent perturbation of size \(\eta\) suffices if \(2L_{D_3}\eta\) is below that gap. A top-two set, if later used, requires the third-minus-second gap instead. These are latent-code certificates; a source-input certificate additionally needs a bound through preprocessing, the frozen producer and cap.

## 5. Gauge dependence and explicit counterexamples

**Flat geometry, rotating frame.** For any orthogonal \(O(z)\), the coframe \(\widetilde A=O(z)A\) has the same tensor \(G\). Its vector integral generally changes. In two dimensions take \(G=I\), \(A=I\), and \(\widetilde A(x,y)=\operatorname{Rot}(x)\). Along the x-axis from 0 to \(2\pi\), integrating the first column of \(\widetilde A\) gives zero, despite Euclidean separation \(2\pi\). The proposed parameterization avoids this arbitrary left-orthogonal gauge by choosing the unique SPD square root \(A=\sqrt G\) in the common latent coordinate basis. It does not become invariant to arbitrary nonlinear reparameterization of that basis.

**Path dependence with a smooth SPD coframe.** Let \(A(x,y)=\operatorname{diag}(1,e^x)\). From (0,0) to (1,1), the straight integral is \((1,e-1)\), x-then-y gives \((1,e)\), and y-then-x gives (1,1). At endpoint (0,1), the straight-map Jacobian is \(\left[\begin{smallmatrix}1&0\\1/2&1\end{smallmatrix}\right]\), while \(A=I\). This example addresses interpretation, not the bounded family directly.

**Triangle failure inside the tensor bounds.** Take
\[
A(x,y)=\operatorname{diag}(1+.9e^{-(y/.05)^2},1).
\]
It has eigenvalues in [1,1.9] and \(\operatorname{tr}(A-I)\le.9<1\), so it is representable by the rational rank-one coframe family as a function, independently of a particular network width. For a=(-1,0), b=(1,0), c=(0,1), the direct three-node score square root is 3.8, but \(D_3(a,c)+D_3(c,b)\) is about 2.831. Thus the actual routing dissimilarity is not a metric even within the advertised tensor bounds.

**A chart fold despite strict positive definiteness.** In polar coordinates in two dimensions, set
\[
h(r)={r^6\over.05^6+r^6},\quad b(r,\theta)=.48h(r)\sin4\theta,
\quad
A=1.49I+b
\begin{bmatrix}
-\sin2\theta&\cos2\theta\\
\cos2\theta&\sin2\theta
\end{bmatrix}.
\]
Define \(A(0)=1.49I\). This is smooth at zero: each angular numerator after multiplication by \(r^6\) is a degree-six polynomial. Eigenvalues lie in [1.01,1.97], and \(\operatorname{tr}(A-I)=.98<1\). Embed this block with identity in the other 30 dimensions. It fits the pointwise low-rank rational family: choose \(B=(A-I)^{1/2}\) in the block and \(R=B/\sqrt{.02}\). That representation does not assert exact realizability by the chosen width-64 neural network.

For prototype zero, the three-node feature maps
\[
z_1=(.876617945489,.481187050581),\quad
z_2=(.481187050581,.876617945489)
\]
to the same feature \((1.097359344172,1.097359344172)\) within \(2.3\times10^{-16}\). Their separation is .559223734561. At \((1/\sqrt2,1/\sqrt2)\), the feature Jacobian determinant is approximately −.634685. The fixed canonical path makes a deterministic map, but positivity of its constituent tensors does not ensure that map is injective. This defeats a universal no-fold claim; it does not show learned fields cannot help finite neighborhood recovery.

**An integrable null case.** For \(f(x,y)=(x+.15x^2,y)\), \(A=J_f=\operatorname{diag}(1+.3x,1)\) on a domain where it is positive, the three-node feature equals \(f(z)-f(p)\) exactly. A coordinate network or polynomial map can provide the same information without segment evaluations. More generally, a useful field may simply be an expensive way to learn Euclidean coordinates. That explanation is tested directly.

Finally, a displayed chart \(y=H(\psi_p(z),t_p)\in\mathbb R^3\) has Jacobian rank at most three. Its pullback is singular on a full 32D domain. Neither a positive hidden tensor nor an injective 32D chart feature permits a global 32D-to-3D isometry. If the common producer has already conflated two source records, all three operators inherit that loss.

## 6. What the CPU fixture establishes

[round2_checks.py](round2_checks.py) uses only standard-library Python, one worker, 512 MiB address-space and ten CPU-second limits, with thread environment variables set to one and the device visibility variable empty. It fits nothing. It checks 43 small synthetic cases, including coincidence, \(10^{-12}\) separation, near-radius-four endpoints and antiparallel points, using scalar forward dual-number differentiation and central finite differences through the score, feature and a nonlinear scalar chart. It also executes one actual 32→64→256 field forward pass.

The [receipt](round2-checks-results.json) reports maximum normalized derivative disagreement \(8.25\times10^{-10}\), prototype-Jacobian error \(6.84\times10^{-12}\), variance-identity error \(1.05\times10^{-15}\), and no nonfinite values or bound failures. The integrable-control error is \(2.23\times10^{-16}\). The fold and triangle failure are reproduced rather than merely described. These are FP64 reference checks, not native tensor/backward qualification, arbitrary-parameter gradient coverage, source-quality evidence, or throughput measurements.
