# Mathematical checks shared across architecture reviews

**October 30, 2026. Coordinator derivations, not new corpus results.** These checks help distinguish mechanisms and prevent attractive architecture names from carrying claims that their equations do not support. They do not rank the eight tracks before independent submission.

## 1. A network changes which coordinate forces can act independently

Write a pointwise projector as \(y_i=f_\theta(x_i)\in\mathbb R^d\), with parameter Jacobian \(J_i\in\mathbb R^{d\times P}\). For one pair, let \(\delta=y_i-y_j\), \(v=\nabla_\delta\ell(\delta)\), and \(D=J_i-J_j\). Under infinitesimal gradient descent on that pair alone,

\[
\dot\theta=-D^Tv,\qquad
\dot\delta=-DD^Tv.
\]

The positive semidefinite matrix \(DD^T\) measures how this parameterization allows the pair to respond. A large output-space repulsive gradient need not produce large separation when that gradient lies near its null space. For a differentiable radial loss \(\ell(s)\), \(s=\|\delta\|^2\),

\[
\dot s=-4\ell'(s)\delta^TDD^T\delta.
\]

An isolated repulsive pair, \(\ell'(s)<0\), cannot decrease its squared distance to first order; it can nonetheless have negligible movement. With several pairs the update includes cross terms \(-D_aD_b^Tv_b\), which can oppose the intended motion of pair \(a\). This is a local continuous-time statement, not a finite-step Adam guarantee.

This derivation motivates measuring parameter-gradient conflict, activation saturation and the response of selected source-neighbor/non-neighbor pairs. An expert, skip path or conditional chart may help by changing these Jacobians even if a sufficiently large generic MLP has the same approximation capability. More parameters alone do not ensure the relevant Jacobian directions improve.

**Exact collisions need a separate diagnosis.** At \(\delta=0\), a differentiable radial loss with finite \(\ell'(0)\) supplies zero pair force. Two inputs sharing an entirely dead final ReLU region may also have equal relevant Jacobians. Multiplying that pair's loss weight does not create a missing first-order direction. Other training examples can change the shared activations; the collision is not necessarily permanent. Singular or nonsmooth losses require their actual implementation and regularization to be analyzed rather than applying this formula blindly.

This is an independent chain-rule calculation. The empirical motivation is related to the loss/parameterization interactions studied in [Huang, Wang and Rudin, Sections 3–4](https://arxiv.org/html/2411.15894v1), whose experiments do not establish the cause of our current collisions. Their hard-negative intervention also changes the training objective, so it cannot serve as an architecture-only comparison without a matched loss/sampler control.

## 2. Fixed-memory attention has a strong algebraic baseline

For one query and frozen serving keys/values,

\[
\pi_j(q)=\operatorname{softmax}_j((q^Tk_j+b_j)/\tau),\qquad
o(q)=\sum_j\pi_j(q)v_j.
\]

This is exactly a softmax hidden layer followed by a linear output map. If \(q=W_qx+a\), it is a factored affine-logit network in \(x\). Calling its stored weights a memory does not by itself make it more expressive than the equivalent computation. Multiple heads, nonlinear queries, chart-conditioned values, per-point token interactions and recurrent reads can add useful structure, but need separate ablations.

For fixed values, its query derivative is

\[
\frac{\partial o}{\partial q}
=\frac1\tau\left[\sum_j\pi_jv_jk_j^T
-\left(\sum_j\pi_jv_j\right)\left(\sum_j\pi_jk_j\right)^T\right].
\]

Saturation onto one key drives this covariance toward zero. Very uniform weights can also remove useful distinctions when keys or values have little variation. These are risks to test, not a reason to reject attention categorically. A raw-input/residual path and useful learned key geometry are candidate remedies.

Gaussian landmark weights have logits

\[
-\|q-k_j\|^2/(2\sigma^2)
=q^Tk_j/\sigma^2-\|k_j\|^2/(2\sigma^2)+\text{query-only constant}.
\]

Thus dot-product attention equals this Gaussian smoother only with the corresponding key-norm bias, or when key norms are equal. A reviewer should reject an unqualified RBF equivalence for arbitrary keys.

Finite learned tokens frozen after training are compatible with independent insertion. Attention across the arriving query batch generally is not: another arrival can change a point's coordinate. A fixed training-derived support memory can satisfy an atlas contract, but its rows, original input dimensions, lookup, version and bytes must be counted. Attention does not waive those costs.

## 3. Some high-dimensional neighbor relations cannot fit one 2D frame

Consider a center \(x_0=0\) and six leaves \(x_i=e_i\) in \(\mathbb R^6\). Each leaf has the center as its unique nearest neighbor: center distance is 1 and every other leaf is at distance \(\sqrt2\). Suppose a single 2D layout preserved all six strict leaf-to-center relations. Among the six rays from the projected center, two make an angle at most \(60^\circ\). Let their radii satisfy \(r\ge s>0\). Their squared separation obeys

\[
r^2+s^2-2rs\cos\alpha\le r^2+s^2-rs\le r^2.
\]

The outer leaf then has another leaf at least as close as the center, contradicting strict preservation. Coincident points do not rescue strict nearest-neighbor relations. This is a direct small counterexample; it does not estimate how often the obstruction occurs in either corpus.

The relevant geometric background is the planar nearest-neighbor angle/degree restriction in [Eppstein, Paterson and Yao, Section 2](https://ics.uci.edu/~eppstein/pubs/EppPatYao-DCG-97.pdf). Exact neighbor-graph realizability is a distinct question from preserving distances; [Schibler, Suri and Xue, Sections 1–2](https://drops.dagstuhl.de/storage/00lipics/lipics-vol332-socg2025/html/LIPIcs.SoCG.2025.73/LIPIcs.SoCG.2025.73.html) study that distinction and algorithms under realizability assumptions.

**Scope:** this does not imply an upper bound on our B15/B250 scores, that a corpus is a star, that 3D solves every neighborhood, or that the current 2D network is near its best possible map. A higher-dimensional internal layer cannot remove this final-frame obstruction if ranking still uses a single 2D Euclidean coordinate. Named charts can distribute the relations across frames, at the price of routing, duplicated membership and transitions. Those are real architectural changes that need their own accounting.

## 4. A context-free student cannot resolve inconsistent chart targets

For a fixed input with target coordinates \(t_c\) in several chart frames and positive weights \(w_c\), define \(W=\sum_cw_c\) and \(\bar t=\sum_cw_ct_c/W\). Then

\[
\sum_cw_c\|y-t_c\|^2
=W\|y-\bar t\|^2+\sum_cw_c\|t_c-\bar t\|^2.
\]

The second term is irreducible for a single output \(y=f(x)\). Greater width, more data or a stronger optimizer cannot make that particular objective achieve zero. A chart-conditioned function \(f(x,c)\) changes the information supplied to the predictor. Aligning compatible frames changes the targets. Neither should be presented as just a more successful fit of the original problem.

Low coordinate MSE can therefore coexist with poor source-neighbor recovery; the coordinate mean need not preserve either chart. This matches the specific failure documented in [Design Space Round 2](../basemap-design-space/round2/report.md). It does not show that all teachers conflict, or that a source-neighborhood objective is automatically sufficient.

## 5. Routing coverage and local geometry have an exact decomposition

Let \(T_q\) be the fixed full-population source15 truth, \(W_q\) the union of references actually made eligible by the router, and \(C_q^B\subseteq W_q\) the final coordinate-ranked candidate set of at most \(B\) distinct rows. Define

\[
\mathrm{coverage}_q=|T_q\cap W_q|/15,\qquad
R_q^B=|T_q\cap C_q^B|/15.
\]

Then

\[
1-R_q^B=(1-\mathrm{coverage}_q)
+(\mathrm{coverage}_q-R_q^B).
\]

The first term is routing exclusion. The second is eligible neighbors missed at the candidate budget. It also contains budget limits and cross-chart candidate aggregation effects, so it is not a pure distortion scalar without further controls. A conditional score using only \(T_q\cap W_q\) can explain local behavior but must not replace the full-source score; explicitly report zero-coverage queries where that conditional quantity is undefined.

An honest comparison reports both fixed-routing geometry changes and fixed-geometry routing changes, with payload and overlap budgets matched. If local chart coordinates lack a common metric, specify how distinct candidates from multiple charts receive the total budget. Do not rank by a secretly consulted high-dimensional source distance and label that 2D placement.

The displayed set formulas use the no-tie case for clarity. Numerical work must use the benchmark's fractional source/map boundary-tie masses, retaining total source mass 15; the exclusion decomposition still holds. Never switch tie policy to make an architecture look collision-free.

## Review implications

Every track should identify which object it changes: available input/context, parameter Jacobians, objective, hidden metric, output dimension, eligibility, coordinate frames or compute/state budget. Several may change together in a practical model, but its experiment must isolate at least the mechanism used to justify spending more GPU time.

The final program should reserve tests of activation failure and simple structured baselines. It should also preserve room for architectures whose benefit is routing or transition quality rather than only raising a pooled B15 score. None of these checks justifies rejecting a whole family after an undertrained proxy.
