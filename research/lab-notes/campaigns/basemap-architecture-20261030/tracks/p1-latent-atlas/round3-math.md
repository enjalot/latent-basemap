# P1 round 3: local probe feedback, exact measures and limits

This accompanies [the complete proposal](round3-proposal.md). All derivations below concern the declared finite training population and frozen source features. They do not certify a learned basemap. The optional synthetic fixture uses only small scalar arrays and standard-library arithmetic.

## 1. A capacity objective with a fixed meaning

Let the frozen probe source be `u_i∈R^64`, `||u_i||≤1`. For leaf c, responsibilities satisfy `π_ic≥0`, `Σ_cπ_ic=1`. Put `M_c=Σ_iπ_ic`, `μ_c=Σ_iπ_ic u_i/M_c`, and

`Σ_c = (1/M_c) Σ_i π_ic (u_i−μ_c)(u_i−μ_c)ᵀ`.

For an orthonormal rank-r basis U, the average squared affine reconstruction error is

`J_c(U)=tr(Σ_c)−tr(UᵀΣ_c U)`.

The spectral variational principle gives the exact minimum `tr(Σ_c)−Σ_(k=1..r) λ_ck`, obtained by a leading eigenspace. Consequently

`L_cap^*(π) = (1/(4N)) Σ_c M_c [tr(Σ_c)−Σ_(k=1..8)λ_ck]`.

The stated probe update exactly minimizes this block at fixed π. The weighted mean is one minimizer; translations inside the selected affine subspace do not change its reconstruction projector. With repeated eigenvalues the minimizing basis need not be unique. Our deterministic projector choice makes the next gradient step reproducible; no claim of smooth differentiation through a repeated eigenspace is needed. The mass-floor check is a numerical/recipe qualification, not an extra term hidden in this formula.

Because μ is a convex average of unit-ball sources, `||μ||≤1`, so `0≤d_ic=||(I−UUᵀ)(u_i−μ)||²/4≤1`. The objective cannot be lowered by shrinking a learned source representation: u is frozen and common to both arms. Replacing U with UQ for any orthogonal Q leaves UUᵀ and d unchanged. An orthogonal change of the entire source frame, accompanied by the same change in μ and U, also leaves d unchanged. No coordinate value from one 2D/3D teacher is averaged with another teacher's coordinate.

This is a reconstruction objective, not the likelihood of a mixture of probabilistic PCA models. In that likelihood, covariance, noise, component priors and posterior responsibilities have a particular probabilistic relation. Here π is a neural tree trained against several external terms, and the whole loop does not inherit EM likelihood monotonicity. [Tipping and Bishop, equations 19–24 and §5.2](https://www.miketipping.com/papers/met-mppca.pdf).

## 2. Local difficulty changes the coarse geometry

Fix a point i and a gate v. Let α_iv be its probability of reaching v, `p_iv=σ(s_iv)`, and let `D_iL,D_iR` be conditional expected leaf residuals under the two child subtrees. Contributions outside v do not depend on s_iv. Therefore

`L_cap(i)=constant+α_iv[(1−p_iv)D_iL+p_iv D_iR]`,

`∂L_cap(i)/∂s_iv = α_iv p_iv(1−p_iv)(D_iR−D_iL)`.

This derivative treats probe residuals and all other logits as fixed. With `s_iv=a_vᵀz_i+b_v`, the code derivative adds `a_v` times that expression over every gate. The encoder receives a signal that moves its current point toward the branch with smaller existing reconstruction cost. The control retains all code/cut/balance/entropy derivatives but removes precisely `β ∂L_cap/∂z`. It does not freeze the whole encoder or replace local source information.

This mechanism has informative stationary failures. If all probes reconstruct a point equally well, every D difference is zero. If every probe spans the same rank-eight source support, `L_cap=0` and the entire capacity gradient is zero. Saturated gates have small `p(1−p)` even if a different child is much better. Normal bounds and clipping control arithmetic; they do not guarantee useful gradients or successful repartitioning.

The coefficient β=.25 is a prospective choice, not tuned on held-out coverage. Under the hypothetical *global* minimizers θ_0 and θ_β of the same feasible family, and with `0≤L_cap≤1`,

`L_base(θ_β) ≤ L_base(θ_0)+β[L_cap(θ_0)−L_cap(θ_β)] ≤ L_base(θ_0)+β`.

This bounds only the aggregate base loss. The code/cut/balance/entropy components can trade against each other; it provides no separate coverage guarantee. Our finite SGD schedule does not even assume global optimality, so the inequality is an interpretive bound, not an admission certificate.

## 3. What the soft surrogate says about hard windows

For depth ℓ let `c_i^ℓ` be the prefix selected by the **greedy serving rule**, and let `η_i^ℓ=1−π_i^ℓ(c_i^ℓ)`. The latter is total variation distance between the soft categorical distribution and the hard one-point distribution. Couple a soft draw with the hard choice: their mismatch probability is η. Two independent endpoint couplings imply

`|Σ_c π_ic^ℓ π_jc^ℓ − 1[c_i^ℓ=c_j^ℓ]| ≤ η_i^ℓ+η_j^ℓ`.

Hence for the unchanged original edge measure

`|E_(w/W) soft_coassignment − E_(w/W) hard_coassignment| ≤ E_(w/W)(η_i^ℓ+η_j^ℓ)`.

Weight the four depth bounds by 1/4 for the actual multilevel cut objective. This expectation weights endpoints by graph incidence, not uniformly by record. Its empirical value is not interchangeable with the point-uniform mean η.

For any fixed leaf costs `d_ic∈[0,1]`,

`|Σ_cπ_ic d_ic−d_i,c_i|≤η_i^4`.

More generally the right side is `η_i^4 (max_c d_ic−min_c d_ic)`. Use this measured-range form when auditing rounded probe/cache arithmetic; the unit bound assumes the exact orthogonal projector and unit-ball source stated above. FP64 probe fitting and FP32 cache/export parity are separate numerical checks, not reasons to treat rounded projectors as exactly orthogonal.

After refitting hard PCA probes, the *training* hard reconstruction cost cannot exceed that of the previous frozen probes evaluated on those same hard training memberships. No held-out inequality follows. Soft error is measured before this refit; held-out hard error uses the refit. The distinction prevents a changed evaluator from being described as an exact soft-to-hard guarantee.

If each visited gate selects a branch with probability at least `1−δ`, `η_i^ℓ≤1−(1−δ)^ℓ≤ℓδ`. Even δ=.05 at four gates gives η≤.18549375 and a two-endpoint bound as large as .3709875. Small-looking per-gate uncertainty can accumulate. Report observed gaps rather than interpreting a loose bound as useful quality.

**Greedy is not maximum-probability leaf.** A two-level example has root right probability .49, left-child right probability .49, right-child right probability .99. Leaves LL,LR,RL,RR have probabilities `.2601,.2499,.0049,.4851`. Greedy serving chooses LL, so η=.7399. Substituting `1−maxπ=.5149` is wrong. Put d_LL=0 and every other d=1: the soft/hard cost gap is .7399, explicitly violating that incorrect bound. The fixture checks this failure.

Uniform probabilities show why soft balance is insufficient. All zero gate logits give π=1/16, exactly balanced soft mass, but every hard tie goes left and all records enter one leaf. The declared hard-tree qualification correctly rejects it. The cut and entropy terms may discourage that state; they do not rule it out by proof.

## 4. Exact stochastic measures

The routing positive measure is the fixed original directed-edge measure `w_ij/W`. Every update uses that same denominator even when i,j route apart. Thus

`E_sample[1−π_i^ℓ·π_j^ℓ]=Σ_ij (w_ij/W)(1−π_i^ℓ·π_j^ℓ)`.

Conditioning the draw on co-membership would instead change the normalizing constant and let the optimizer erase difficult cross-window targets. It is not an implementation of this objective. The source graph is not rebuilt around the learned representation.

For balance, independent uniform-record batches A,B have means m_A,m_B with expectation m. Therefore

`E[(m_A,c−1/K)(m_B,c−1/K)]=(m_c−1/K)^2`.

At fixed parameters, differentiating both factors yields the corresponding unbiased gradient. A one-batch square adds `Var(m_A,c)` to the expectation and its derivative. The two-batch estimator can be negative for an individual batch; clipping it at zero would bias the objective. Finite-population independent draws with replacement satisfy the identity exactly, including a one-record batch. The tiny fixture enumerates every A/B pair.

For code negatives, `N_i` is the complement of self, duplicate-family and every original positive in either direction, in the entire training support. If N_i is nonempty, draw each negative independently with probability `1/|N_i|`. The exclusion convention is the same in both arms; use identical sampled IDs, not merely identically seeded independent samplers whose different rejection paths could desynchronize. If N_i is empty, the log-softmax denominator is just its positive term, giving zero loss. Do not condition the positive-edge distribution on N_i being nonempty. This is an exact finite sampled objective, without claiming a marginal-negative information bound.

For a frozen head tree, the positive-incidence sampler has probability `(1/A)(w_ij/d_vi)` and weight `A ω_ell d_vi/W_ell`, so its expected coefficient is `ω_ell w_ij/W_ell` at each eligible node. The independent negative measure is

`q(v,i,j)=ω_ell (W_v/W_ell)(1/|S_v|)(1/|N_vi|)`

on the declared complement N_vi, plus explicit empty atoms of mass `ω_ell(W_v/W_ell)/|S_v|` when N_vi is empty. This includes zero-positive-degree anchors. Do not renormalize nonempty mass to one. Within an arm, unchanged-root and fitted-head evaluation use exactly the same membership. Across arms the W_v/W_ell and eligibility sets generally differ: that is the partition intervention, not a matched-C geometry contrast. The prior expanded fixture already catches family omission, outgoing-only exclusion and positive-degree-weighted negative anchors; preserve it as an execution prerequisite.

## 5. Constructive source-neighbor failure

Consider the four unit points `(1,0),(-1,0),(0,1),(0,-1)`. Partition by axis: the two horizontal points in one chart and the two vertical points in another. Each chart has an exact affine rank-one reconstruction, equal payload two, and zero reconstruction cost. Every point's two tied nearest neighbors are the two points on the other axis, at distance sqrt(2); its same-axis chart mate is at distance two. Under complete fractional ties, source-top1 eligible mass is **zero** for every query. No local coordinate function can recover an excluded source neighbor.

An adjacent-pair partition also has zero affine rank-one error (any two points define a line), equal payload two, and eligible source-top1 mass 1/2. Thus even among equal-capacity, equal-error and equal-size partitions, the proxy cannot identify the more useful windows. The graph term distinguishes these arrangements; its presence still does not guarantee the optimizer finds a good one or that its tradeoff coefficient protects hard coverage.

The example embeds in a larger source space. It is not proof that the particular rank-eight recipe will fail on OpenAlex; it proves that reconstruction error alone cannot certify the intended neighbor property. Conversely, a source that already lies in one rank-eight affine subspace gives zero error to many partitions and makes the proposed feedback uninformative. These are distinct failures: misleading low error versus no gradient.

The 32D hidden representation is not a 32D display. Even zero error of a rank-eight probe says nothing about embedding all source orders into a persistent 3D chart. The head must be evaluated directly. The R1 learned2/32 contrast remains a distinct output-width intervention with matched source supervision, body, events and serving payload; no dimensionality claim follows from comparing this β pair.

## 6. Resource arithmetic and parameter fairness

Encoder count is `(64×128+128)+(128×32+32)=12,448`. Gates add `15×33=495`. Hadd training count is `64×64+64 + 30(64×16+16×128+16)+3×64=96,992`. Exact folding `C_v=B U_v` removes every U and B at serving, leaving `4,160+30(2,048+16+48)=67,520` head values. A path touches `4,160+4×2,112=12,608`; encoder plus four gates makes 25,188 new active values. Complete new serving values are 80,463, without the 9,216 probe values. Root/PCA common state is 3,596,292 values; complete served weights total 3,676,755.

Encoder dense FLOPs are `2(64×128+128×32)=24,576`; visited gates add `4×2×32=256`; compiled Hadd gives `2[64×64+4(16×128+3×16)]=24,960`. Their sum is 49,792 for leaf or all-prefix outputs when each prefix sum is retained. The root and PCA, activations, normalization, sigmoid/dispatch and coordinate payload are additional. Prefix accumulation adds small vector operations excluded from this dense-product count and included in measured latency.

Let `B=1,024`, `Nwarm=20,480B`, `Nroute=2×40,960B`, `Nhead=2×81,920B`. Then `Nwarm+Nroute=104,857,600`, code negatives are sixteen times that, calibration records are `2Nroute=167,772,160`, and encoder endpoint occurrences are `18(Nwarm+Nroute)+2Nroute=2,055,208,960`. Head endpoint occurrences are `12Nhead=2,013,265,920`. These are upper bounds before ID/view reuse. Dense forward work is approximately 50.51TF and 66.74TF respectively; training arithmetic additionally includes backward, optimizer and every sampling/preparation path. Seven required probe fits (three soft and four hard, including fixed half/final diagnostics) are separate streamed preparation work. No timing has been measured.

The parameter match isolates extra capacity feedback, not identical optimization trajectories or identical eligible head events. No extra local parameters are allocated to the candidate. A fair implementation gives the β=0 control exactly the same supported architecture, data and completed horizon. It is permitted to skip the mathematically zero capacity-gradient computation; report the resulting actual training-time difference rather than adding dummy gradients to pretend the algorithms have equal cost.
