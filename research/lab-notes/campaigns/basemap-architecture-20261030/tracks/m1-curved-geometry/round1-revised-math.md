# M1 revision: stable tangent-input geometry and exact experimental identities

This supplements, without overwriting, [math.md](math.md). The original Lorentz log, parallel transport, product metric and flattening-bound derivations survive review. This note supplies the actual bounded numerical path, the revised loss/scale derivatives, overlap objective and top-2 stability certificate. The specification it implements is [round1-revised.md](round1-revised.md).

## 1. A smooth distance/log/transport primitive without near-coincidence acosh

Let p,v∈R^d be **orthonormal origin-tangent coordinates**, not ambient hyperboloid coordinates, with norms ≤4. Let c∈[0,1], including the flat control. Define entire functions

\[
C(t)=\cosh\sqrt t=\sum_{n=0}^\infty\frac{t^n}{(2n)!},\quad
A(t)=\frac{\sinh\sqrt t}{\sqrt t}=\sum_{n=0}^\infty\frac{t^n}{(2n+1)!}.
\]

With k=√c, the physical Lorentz point is `P=(C(t)/k,A(t)p)` for t=c||p||². This representation is for the derivation; implementation does not materialize it. Let z=c||v||², δ=v−p and D=δ·(v+p). Compute D directly from the difference rather than subtracting squared norms. For a smooth F, write `F[t,z]=(F(z)−F(t))/(z−t)` with its derivative value at coincidence. Its analytic series is

\[
C[t,z]=\sum_{n=1}^\infty\frac{\sum_{j=0}^{n-1}t^jz^{n-1-j}}{(2n)!},\quad
A[t,z]=\sum_{n=1}^\infty\frac{\sum_{j=0}^{n-1}t^jz^{n-1-j}}{(2n+1)!}.
\]

The inner polynomial obeys `h_0=1, h_n=t*h_(n−1)+z^n`. The qualification uses n≤24, all positive terms for 0≤t,z≤16. The omitted terms at this bound are much smaller than FP64 rounding. This deliberately simple O(24) implementation is a reference, not a claim of optimal device cost.

The stable spatial ambient difference and scaled time difference are

\[
\Delta_s=A(z)\delta+cD A[t,z]p,
\qquad T=D C[t,z],
\qquad \Delta_0=\sqrt c\,T.
\]

Indeed, `(z−t)=cD`, so these equal `A(z)v−A(t)p` and `(C(z)−C(t))/sqrt(c)` without subtracting their large nearly equal values. Define

\[
U=\|\Delta_s\|^2-cT^2,
\qquad q=cU/4.
\]

The Lorentz chord identity gives `alpha−1=cU/2=2q`, where alpha=−c⟨P,H⟩. Therefore

\[
d_H^2=U F(q),\quad F(q)=\frac{\operatorname{asinh}^2\sqrt q}{q},\quad
B(q)=\frac{\operatorname{asinh}\sqrt q}{\sqrt q\sqrt{1+q}}.
\]

F(0)=B(0)=1. For q<1e−4 the implementation uses eight nonconstant terms. Coefficients of B obey `b_0=1`, `b_n=−2n b_(n−1)/(2n+1)` and coefficients of F are `b_n/(n+1)`, because `(qF(q))'=B(q)`. Thus `B=1−2q/3+8q²/15−16q³/35+…` and `F=1−q/3+8q²/45−4q³/35+…`. Above the threshold ordinary FP64 sqrt/asinh is used. The branches agree to much better than FP64 precision at the boundary.

Now combine the correct Lorentz log and transport **algebraically before evaluating**. The spatial part at the origin is

\[
\boxed{\tau(p,v;c)=B(q)\left[\Delta_s-
\frac{c(T+U/2)A(t)}{C(t)+1}\,p\right].}
\]

To verify, write log=`B(q)(H−alpha P)` and transport it to the origin. Its spatial result is `B(q)[H_s−(H_0 sqrt(c)+alpha)/(P_0 sqrt(c)+1) P_s]`. Replacing large differences with `Delta_s`, `C(z)−C(t)=cT`, and `alpha−1=cU/2` gives the boxed expression. No extra sqrt(c) belongs in τ.

This is the actual composed chart feature, not merely a stable scalar distance pasted onto an unstable log. At p=v, δ=D=Delta_s=U=q=τ=0 exactly, while the polynomial expressions retain their derivatives. At c=0, A=C=1 and the same expression gives `τ=v−p`, `d²=||v−p||²`; no division by c or norm occurs. It also handles either endpoint at the origin without normalizing a zero vector.

U still subtracts two nonnegative terms. The bounded radius controls that conditioning; it does not eliminate rounding. At c≤1 and origin radii≤4, roughly `cosh(8)` supplies a conservative scale for the relevant radial cancellation factor. The relative test tolerance 2e−11 is deliberately looser than a few thousand FP64 epsilons. Negative U or any nonfinite result is a recorded error and failed qualification, **never an absolute-value or zero clamp**. The input cap is part of the primitive's domain. Near-identical represented FP64 tangent inputs preserve small distances down to the tested 1e−17 separations; identical rounded inputs cannot be separated by any algorithm.

For auxiliary identity checks, transport τ back to p:

\[
u_0=\sqrt c(P_s\cdot\tau),\qquad
u_s=\tau+\frac{c(P_s\cdot\tau)}{1+\sqrt cP_0}P_s.
\]

Then test tangency, exp_P(u)=H and transport back to the origin. The script performs these checks separately from the stable-forward versus 90-digit Decimal reference comparison. Materialized ambient identities are suitable as bounded tests, not the proposed near-coincidence implementation.

## 2. Derivatives and qualification scope

The qualification implements forward dual-number AD through exactly those polynomial/elementary branches. Endpoint and curvature derivatives of `(d²,τ,SiLU(.3+.17Σ(i+1)τ_i))` are compared with finite differences. The scalar SiLU check ensures composition is differentiated, rather than checking only an isolated distance identity. A separate three-output biased toy decoder demonstrates output-rounding ties; it is not a learned model.

At c=0, expanding the exact metric gives

\[
d_H^2(p,v;c)=\|p-v\|^2+
\frac c3(\|p\|^2\|v\|^2-(p\cdot v)^2)+O(c^2R^6).
\]

The automatic c derivative matches the area-squared term. Collinear pairs have **exactly** curvature-independent intrinsic distance for the chosen origin-tangent coordinates, not only a zero first-order term. They can still have different chart transport orientations as a joint neighborhood is varied.

145 bounded synthetic cases include c=0/.01/.25/1, origin, coincidence, antiparallel, near-cap and separations 1e−3 through 1e−17. The c=0 finite difference is second-order one-sided within c≥0; other derivatives are central. There is one 16D case and mostly 2D cases, because the formulas are dimension-independent. The [results](primitive-qualification-results.json) report all tolerances, nonfinite/clamp counts and toy ties. Native tensor backward, AMP-head collisions, vectorized reduction order, device parity and throughput remain future gates. No extrapolation from these synthetic tests to source ranks is made.

## 3. Effective loss and scale gradients

For squared distance s and target y, define `t=log(a)+b log(s+epsilon)`, a=1.9328, b=.7905, epsilon=1e−8. Then

\[
\ell=\operatorname{softplus}(t)-(1-y)t,
\quad \partial_s\ell=\frac{b(y-q)}{s+\epsilon},\quad q=(1+e^t)^{-1}.
\]

This avoids evaluating `log(1−q)` after q rounds to one. It is not the unmodified champion's derivative. With s=||y_i−y_k||², the coordinate derivative is `2b(y−q)(y_i−y_k)/(s+epsilon)`. At exact coordinate coincidence it is zero, despite a finite repulsive loss; the fixed epsilon is not an anti-collapse proof. All current fog/rank/cap/repulsion modifiers are disabled in the new objective.

For E endpoint occurrences (E=2B), `M=E^−1Σ||v_u||²`, and scale term `lambda(M−4)²`,

\[
\partial_{v_u}L_{scale}=4\lambda(M-4)v_u/E,
\qquad \lambda=.001.
\]

This gradient reaches the encoder through the cap. Detached running moments alone would not. Repeated endpoint occurrences add their gradients. Each branch's cap, factor units and scalar bounds are shared or explicitly different as described in the card. The scaling identity `c→c/a², v→a v` rescales distances by a; fixed kernel units and a norm target break that exact compensation but do not infer physical curvature.

## 4. Local sampling objective and inverse multiplicity

Let `C_ik=M_i∩M_k`, m_ik=|C_ik|. On retained positive edges, the exact population objective is

\[
L_+=\frac{1}{\sum_{e:m_e>0}w_e}
\sum_{e:m_e>0}w_e\frac1{m_e}\sum_{j\in C_e}\ell_j(e,1).
\]

Local alias mass `w_e/m_e` for each `(j,e)` implements this expectation with unit event weights. The negative objective is

\[
L_-=\frac1{Z^-}\sum_{i\ne k:m_{ik}>0}
\frac1{m_{ik}}\sum_{j\in C_{ik}}\ell_j(i,k,0).
\]

Proposing chart j proportional to n_j(n_j−1), a uniform ordered pair in j, then accepting with probability 1/m_ik yields triple mass `(1/Z0)(1/m_ik)`. Conditioning on acceptance normalizes it by Z−/Z0 and gives the target objective. For at most two memberships, acceptance≥1/2. Positive/negative role counts remain fixed, so the batch expectation is exactly `(1638/16384)L_+ + (14746/16384)L_-`, independent of how many windows would have retained an arbitrary global pair.

Overlap correction applies to both labels. A known-positive pair sampled by the negative distribution receives the negative target by definition. This is a sampled contrastive objective, not an assertion that all unobserved pairs are semantically dissimilar. A comparison of changed memberships changes this conditional objective and therefore must not be called a same-eligibility transform test. The initial four heads share the same memberships and pair events precisely to avoid that conflation.

## 5. Top-k membership and flattening limits

For any metric and fixed prototypes, intrinsic query movement ≤delta changes each distance by at most delta. A top-k set is unchanged if its sorted gap `d_(k+1)−d_(k)>2delta`: every former inside distance can increase by delta and every former outside distance can decrease by delta without crossing. Thus primary membership uses gap2−gap1; top-2 set uses gap3−gap2. Stable-ID ties make membership deterministic but do not give a positive stability radius at a zero gap.

The valid flattening bound for points in a prototype-centered H ball of radius rho is

\[
\|\log_p x-\log_p y\|\le d_H(x,y)\le S(\sqrt c\rho)\|\log_p x-\log_p y\|,
\quad S(t)=\sinh(t)/t.
\]

Parallel transport to the shared origin preserves the tangent norm, so it does not change this bound. An origin cap r≤4 only gives rho≤8, a potentially useless S(8)≈186.31 at c=1. A radius flag is therefore diagnostic, not a quality certificate. Even S(.5)≈1.0422 can reverse a close neighbor cutoff; see the explicit example in the revised proposal. The additional 32→3 mapping needs its own source-rank measurements. No tree theorem, product-space construction or chart covariance statistic supplies them.
