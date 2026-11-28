# P4 mathematics: a jointly learned residual coordinate field

Round 1, 2026-10-30. These are derivations for a proposed architecture, not corpus results. The architecture and experiment card are in [round1-proposal.md](round1-proposal.md). Literature pointers are in [sources.md](sources.md).

## 1. Maps, states, and the distinction between two kinds of scale

Let canonical input x be in R^768. Let P(x) in R^d, d in {2,3}, be an existing frozen parent. Its frozen penultimate neck H(x) is in R^768. Both are functions of x alone. Let

    z_theta(x) = A leaky(B H(x) + b) + U x + a,       z in R^k.

The proposed minimum uses k=32, B:768→256, A:256→32, U:768→32, and leaky slope 0.1. The weights theta=(A,B,U,a,b) are trainable. P and H have no gradients.

A named view has immutable state w=(id,c,r,s), c in R^d, r>0, s in [0,1]. Let R_phi(z,s,c,log r) in R^d be a shared FiLM residual decoder. Define global-frame and local-screen coordinates as

    F_w(x) = P(x) + s r rho/sqrt(d) tanh(R_phi(z_theta(x),s,c,log r)),
    L_w(x) = (F_w(x)-c)/r.

For the global map, c=0 and r=r0; every reference remains eligible. For a local named chart, c and r describe a frozen parent-map box/ball; eligibility is fixed by that parent geometry and a declared halo. Every reference in the chart is evaluated with the same w as the query. Native distances within that named chart use F_w or L_w consistently; their common affine scaling does not change ranks.

The scalar s controls allowed deformation from the parent. It is **not**, by itself, a source-neighborhood radius or evidence of multiscale source fidelity. A second axis, window radius r, changes which population is viewed and which training pairs are emphasized. The minimum experiment changes s with unchanged source pair targets. The atlas extension changes r and pair exposure; it must disclose that additional intervention.

At s=0, F_w=P exactly. Holding a frozen w fixed gives a deterministic pointwise function. Changing w changes the coordinate function; therefore an atlas of these views has contract A, while each fixed global F_s has contract F. No arrival optimization is present.

## 2. How the hidden code can matter to the display

For a small hidden displacement dz at a fixed state w,

    ||D_w(z+dz)-D_w(z)||² = dzᵀ G_w(z) dz + O(||dz||³),
    G_w(z) = J_Dw(z)ᵀ J_Dw(z),                 rank(G_w) <= d.

Here D_w denotes the residual decoder contribution; P(x) is a separate fixed path. More generally the input metric of the full map is J_Fw(x)ᵀJ_Fw(x), still rank at most d. A good Euclidean metric in z does not imply a good displayed metric: most hidden directions lie in the instantaneous nullspace of J_Dw. Joint learning matters only if useful source directions are put into directions the decoder actually uses. It does not make that nullspace disappear.

For one displayed pair delta=F_w(x_i)-F_w(x_j), consider the standard `umap` radial relation q=(1+a t^b)^(-1), t=||delta||², and binary cross entropy

    ell(p,q) = -p log q -(1-p) log(1-q).

Away from t=0,

    d ell/dt = b(p-q)/t,
    d ell/d F_i = 2b(p-q) delta/t.

This radial formula is not the local trainer's historical `legacy_lp` curve, which uses q=1/(1+a||delta||_(2b)). That variant needs its own kernel derivative, while the chain-rule argument below remains unchanged. The experiment must hold the actual registered output kernel fixed across architectures rather than silently switch it to match this convenient derivation.

The gradient entering the bottleneck parameters is

    grad_theta ell = J_zi,thetaᵀ J_Fi,ziᵀ g_i
                   + J_zj,thetaᵀ J_Fj,zjᵀ g_j.

This path is absent when the high-dimensional code is frozen. It is also absent from a teacher-coordinate objective that never scores the actual source relations in the produced display. The proposed causal test is the same decoder, parent, code initialization, pairs, and successful-update horizon, with versus without this path.

The chosen sampled objective is explicit:

    L_display = E_(w,i,j,p)~pi [ ell(p, q(F_w(x_i),F_w(x_j))) ],
    L_latent  = E_(i,j,p)~pi_z [ ell(p, q_z(z_i,z_j)) ],
    L = L_display + lambda L_latent.

pi and pi_z are the registered positive/negative event distributions. This is an expectation over those events, not an assertion that the trainer optimizes dense all-pairs UMAP cross entropy. Latent q_z uses a fixed train-calibrated length scale; otherwise code dilation can alter its gradient balance without changing ranks. The initial lambda is 0.1 after loss normalization per event, with a lambda=0 control; this is a hypothesis choice, not an optimal value. The output kernel is held identical across architectural controls. A d−1-kernel experiment would be a separate objective intervention.

## 3. A sufficient condition for useful joint learning, and why it is strong

Assume on the declared population and named views there exists a residual solution

    F*_w(x)=P(x)+r_w a_w(z*(x)),

with ||F*_w-P|| <= s r rho, a low-dimensional sufficient code z* in R^k, and a decoder a_w that is L_z-Lipschitz in z. Suppose the learned encoder has uniform error <=epsilon_z and the learned residual decoder uniform error <=epsilon_a. Then

    ||F_w(x)-F*_w(x)|| <= r_w (L_z epsilon_z + epsilon_a) = epsilon_w.

For a query and two references, each displayed distance changes by at most 2epsilon_w. A desired neighbor-versus-distractor distance margin greater than 4epsilon_w is therefore sufficient to preserve their order. Repeating this over the relevant cutoff proves a top-B preservation statement for that fixed target solution and population.

The assumptions are the research question: a compatible residual solution may not exist within the movement cap, the code may not be sufficient on unseen families, the decoder may need very large Lipschitz constants, and dense populations can have extremely small rank margins. Lower average coordinate MSE establishes none of these conditions. A 32D latent recall gain also establishes none of them.

## 4. Gradient competition and the actual architectural separation

Because all parent parameters are constants,

    d F_(s=0)(x)/d(theta,phi) = 0.

Detail and latent training cannot move the overview, even if their gradients conflict strongly. This is the principal coarse/detail protection; it uses a frozen function path rather than a large parent-anchor penalty. It also limits capacity: a fixed poor overview and fixed router remain poor at s=0.

Two kinds of conflict remain: different detail states share theta/phi, and latent geometry competes with displayed geometry on theta. Let g_y and g_z be their gradients on a parameter block. A small update -eta(g_y+lambda g_z) changes the display loss by

    Delta L_display = -eta (||g_y||² + lambda g_y·g_z) + O(eta²).

A negative dot product alone is not enough to imply harm. First-order harm occurs when lambda |g_y·g_z| > ||g_y||². Log the norm ratio and dot product on the train-calibration pairs at both checkpoints, separately for A/B/U and the decoder. Do not infer conflict from loss scales alone.

FiLM gives each state its own channel gains/biases while sharing most weights, so the decoder need not implement every scale by changing one common output vector. It can reduce representational competition, but this gradient identity provides no guarantee that it does. A single allowed continuation is a structural split: give a 16D auxiliary-geometric code its own small adapter, a separate 16D display code its own adapter, and prevent auxiliary gradients from entering the display adapter. The decoder still jointly learns with the display adapter. Compare at matched parameters/work. This trades coupling for capacity and is not part of the initial minimum.

## 5. Continuity is weaker than a good transition

Write v(z,w)=rho/sqrt(d) tanh R(z,w). Then ||v||<=rho. For fixed c,r and two scales, if v is L_s-Lipschitz in s,

    ||F_s(x)-F_t(x)|| <= r (rho + L_s) |s-t|.

This bounds coordinate speed, not neighbor turnover. The bound can be huge when the decoder's operator norms are huge. Report measured finite-difference speeds and decoder Jacobian norms; no spectral guarantee is claimed from FiLM or LeakyReLU alone.

For a path w(t) through chart states, differentiating F=P+s r v gives terms r v s', s v r', and s r J_v,w w'. Thus small spatial steps between windows need not produce small motion if r approaches zero, context derivatives are large, or the named-window policy jumps. For the first atlas extension, animate a prospectively fixed parent-to-child path and score intermediate states; do not count endpoint agreement as a transition result.

At small scale, FiLM gains are bounded as gamma=1+0.25 tanh(g), beta=0.25 tanh(b), keeping gamma in [0.75,1.25]. This excludes an exactly zero multiplicative gate from this mechanism. It does not bound the entire decoder's Lipschitz constant and does not prohibit weight cancellation or tanh saturation.

## 6. Identifiability and why no local teacher averaging is needed

The latent chart is non-identifiable under many invertible reparameterizations z'=Tz with a compensating decoder; Euclidean latent supervision partially fixes this to transformations preserving its distances, but does not identify individual axes. A frozen linear source skip is not used to claim axis semantics. Compare hidden geometry by distances, gradients, rank, and source probes, rather than visual axis names.

Every F_w is already in the parent coordinate system. No independently fitted teacher coordinate is a target. The residual displacement cap removes some global scale/translation ambiguity, but still does not make the optimum unique. Independent named charts may legitimately disagree about the same point; smooth shared conditioning constrains this disagreement without proving zero seams.

When coordinate optimization is used as a diagnostic, use one globally indexed U_i per training row and one globally indexed Y_i,s per row and declared scale, not a new coordinate for each sampled context. An auxiliary-coordinate formulation is

    min_(theta,phi,U,Y) L_source(Y) + lambda L_source(U)
    subject to U_i=z_theta(x_i), Y_i,s=F_s(x_i; U_i).

A quadratic-penalty implementation alternates coordinate steps and network steps on

    L_source(Y)+lambda L_source(U)
    +mu/2 sum_i ||U_i-z_theta(x_i)||²
    +nu/2 sum_(i,s) ||Y_i,s-F_s(x_i;U_i)||².

This adapts MAC [S5], not its empirical result. At exact feasibility this equals the corresponding finite-scale neural objective. Its constrained/penalty convergence claims require the appropriate constraint regularity, sufficiently solved subproblems, and growing penalties. A short stochastic run with fixed penalties has none of those guarantees. Score F, U, and Y separately. Better free Y with poor F says something different from lower constraint residual with poor source geometry.

## 7. Explicit failure constructions

**A. A perfect high-dimensional code with a bad display.** Query z_q=(0,0,0), true neighbor z_n=(0.1,0,0), distractor z_b=(0,0,1). Their source Euclidean distances are 0.1 and 1. If the display retains only the first two coordinates, the distractor lands on the query while the true neighbor stays 0.1 away. Increasing the number of unused latent coordinates changes nothing. Direct source-display gradients can alter this decoder, but a frozen code quality report cannot certify that they did.

**B. Arbitrarily small MSE with wrong top-1 ordering.** Let correct one-dimensional teacher coordinates be (query,neighbor,distractor)=(0,epsilon,2epsilon). Predict (0,1.5epsilon,epsilon). Mean squared error is (5/12)epsilon², tending to zero, but top-1 recovery is zero for every epsilon>0. The same construction embeds in 2D or 3D. Dense maps make this margin issue practical, not merely a unit-scaling trick: hold map RMS fixed by adding unchanged far-away points.

**C. Individually good, incompatible coordinate teachers.** On a symmetric set with positions y_i, teachers y_i and -y_i have identical pairwise distances. Their equal-weight squared-error optimum is zero for every i. This creates complete collapse even though each teacher has perfect teacher-relative neighborhoods. Conditioning on teacher identity can represent both, but the interpolation (1-2s)y_i still collapses at s=1/2. Our family avoids the coordinate average and directly scores each output; it does not inherit a theorem that intermediate scales are good.

**D. Non-rectifying networks can still collapse.** If all F_i coincide, any differentiable radial pair loss ell(||F_i-F_j||²) has output gradient proportional to F_i-F_j and hence zero, when regularized to a finite value at zero. Removing the all-off final ReLU eliminates one measured mechanism, not every stationary collapse. Initialize the trainable output with small nonzero weights, monitor collision groups and Jacobians, and retain the activation-only control. No per-query random jitter is permitted as a geometry repair.

**E. The bottleneck can be too narrow.** Distinct source neighborhoods can satisfy z_theta(x_i)=z_theta(x_j). Every shared decoder state then sees the same residual code, so any remaining difference is only P(x_i)-P(x_j). If that is also zero, all named charts coincide for the two points. More decoder width cannot recover discarded information. This is why k=64 is a distinct follow-up, not a promise that k=32 is sufficient.

**F. Output dimension remains a constraint.** A regular (d+1)-simplex has d+2 vertices with all pairwise distances equal and a centered Gram matrix of rank d+1. An isometric display in R^d has centered Gram rank at most d, so cannot preserve those distances. Neither hidden dimension nor a conditional decoder changes the rank bound for one displayed view. This is a distance counterexample, not an impossibility theorem for the corpus's source15 metric.

**G. Window exclusion survives perfect local geometry.** If a frozen chart contains C of a query's normalized full-source neighbor mass, recall at every budget is at most C. The identity 1-R=(1-C)+(C-R) separates routing exclusion from within-window distortion. A more expressive decoder cannot recover a neighbor absent from the loaded population.

## 8. Tiny checks performed

[cpu_checks.py](cpu_checks.py) verifies the single-pair chain-rule derivative, parameter/MAC counts, constructions A–D, and scalar pointwise reorder/s=0 invariance. [cpu-checks.json](cpu-checks.json) records the outputs. The derivative error is approximately 1.4e-12. The synthetic 307-input terminal-ReLU example has 1 output versus 307 for a leaky counterpart; this is not a replay of the MONET records.

Execution used one worker, nice 19, all prescribed thread limits, CUDA_VISIBLE_DEVICES empty, /usr/bin/python3 -S, and a 256 MiB address-space cap. /proc/self/status reports about 12 MiB peak resident memory. The launcher-inclusive getrusage high-water figure is about 529 MiB and is reported separately rather than mistaken for the script's resident footprint. An initial `python` command failed because only `python3` is available; it did not execute the sketch. No learning, corpus vector access, or accelerator call occurred.
