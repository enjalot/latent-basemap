# M4 round 4 mathematics: qualification is not a new coordinate view

October 30, 2026. Proposed derivations and finite synthetic checks. No corpus outcome, sampling assumption or production calibration has been established.

## 1. Two different questions about one region

Fix a reference population P, a coordinate release, one owner, three complete views j=0,1,2, a region V and a query law D conditional on V. Let `a_j(q;P)=.5 R_j(15)+.3 R_j(250)+.2 R_j(2000)` in [0,1], using the same full-source truth, complete tie handling and candidate eligibility as R2. Write `A_j=E[a_j|V,P]`, `O_p=E[max_j a_j|V,P]` and `O_r=max_j A_j`. For any one-view decision J(V),

`O_p − A_J = H_V + Regret_V`,
`H_V = O_p − O_r ≥ 0`,
`Regret_V = O_r − A_J ≥ 0`.

This is an exact identity for population expectations or a common finite weighted cohort. It is the R3 decomposition; it does not depend on how J was learned. H is zero exactly when one view maximizes utility almost surely, with ties permitted. An oracle changing views for individual queries is not the scene we serve.

Round 4 asks a separate tolerance question. Define pointwise deficit `d_j=max_m a_m−a_j`, loss `b_j=1[d_j>epsilon]`, and regional tail risk `p_Vj=Pr(d_j>epsilon|V,P)`. Fix **epsilon=.02**, **alpha=.10**, **delta=.05** before outcomes. These are prototype design tolerances, not measured perceptual preferences. A view is adequate under this criterion when p_Vj≤alpha. A one-view region can be intrinsically inadequate when `min_j p_Vj>alpha`. This tail criterion differs from mean-optimality and from absolute source fidelity.

Because 0≤d≤1,

`epsilon*p_Vj ≤ E[d_j|V,P] ≤ epsilon+(1−epsilon)*p_Vj`.

The lower inequality can be strict when p>0; the weak form suffices. Taking minima over j gives `epsilon*min_j p_Vj ≤ H_V ≤ epsilon+(1−epsilon)*min_j p_Vj`. Consequently p≤.10 implies mean deficit at most .118 at epsilon=.02—a loose **relative-to-bank** guarantee. It does not imply a .02 mean regret bound, B15 superiority, adequate source coverage or a good map. If all views have zero utility, every d_j is zero and all pass despite being useless. Whole-system quality needs separate controls.

Mean prediction alone cannot identify H or p. Compare two equally weighted query types. Region A has utilities `(.5,.5,0)` for both types; region B has `(1,0,0)` and `(0,1,0)`. Both have A=(.5,.5,0), so a perfectly calibrated mean predictor reports the same scores. Region A has H=0 and p_0=p_1=0; region B has H=.5 and p_0=p_1=.5, p_2=1. A third uncertainty output would require information or supervision about this joint utility distribution. It is not obtained by interpreting a softmax of A as confidence.

## 2. Finite simultaneous tests, with explicit assumptions

Freeze the 160 region predicates before calibration: full owner plus nine 4×4 subrectangles per owner in the fixed 8×8 grid. Freeze the bank and P independently of the calibration query sample. Assume distinct calibration **families**, each represented by one fixed canonical query, are iid from D; conditional on membership in any fixed V, their b_j values are iid Bernoulli(p_Vj). Families must be independent statistical units, not merely different IDs. Deployment must use the same conditional query law and exact P. A finite sample without replacement from a fixed pool is not literally this binomial model; its own sampling law would need a separately registered bound.

The n_V families in a region and their errors k_Vj yield a fixed-view binomial test. There are M=160×3=480 region/view pairs and two directions per pair. Set `s=delta/(2M)=1/19200`. For `K~Binomial(n_V,alpha)`, define

`p_good = Pr_alpha(K ≤ k_Vj)`,
`p_bad = Pr_alpha(K ≥ k_Vj)`.

Mark GOOD when `p_good≤s`; mark BAD when `p_bad<s`. The first rejects `p_Vj>alpha`; the second rejects `p_Vj≤alpha`. Binomial monotonicity and validity of discrete tail p-values give at most s probability of an incorrect declaration in either direction. Conditional on n_V this remains true; averaging over random n_V preserves it. When n_V=0 both tail p-values are one, so neither declaration is made.

Union bounding all 960 tests gives probability at least 1−delta that **every declared GOOD view has p≤alpha and every declared BAD view has p>alpha**, simultaneously. Region overlaps make tests dependent but do not invalidate this union bound. They do invalidate treating the 160 regions as 160 independent calibration observations. Our independent units are the original query families. The familiar multiple-testing risk-control connection is stated in [Learn then Test, Theorem 1](https://arxiv.org/html/2110.01052v4); the finite binomial specialization and all application assumptions here are ours.

Let G_V be the GOOD set and B_V the BAD set. Select

```
if G_V is nonempty:
    J = smallest ID maximizing empirical mean a_j among j in G_V
    return ONE_VIEW(J)
elif B_V contains all three views:
    return NO_ADEQUATE_SINGLE_VIEW
else:
    return INSUFFICIENT_EVIDENCE
```

Data-dependent choice among GOOD views is allowed by simultaneous validity. **Do not apply the R2/R3 m0 margin after this step:** it could substitute a non-GOOD view. The R4 rule is an explicit change of policy, while all coordinate releases stay fixed. Equality of empirical means uses the smallest ID; no learned model or confidence head is fitted.

For any mixture over accepted region IDs, the true error probability remains ≤alpha if queries within each region follow its calibrated D conditional on V. Mixture weights may vary; changing the within-region query law through user intent or source-dependent selection is not covered. A certificate is not a claim that every displayed record is well served, that each finite visit has at most 10% errors, or that arbitrary overlapping viewports have been calibrated.

The guarantee is over calibration sampling, conditional on a bank/region/P fixed independently of that sample. It is not automatically conditional on a later admission event using the same labels. A predeclared fixed D bank can be analyzed before admission, but post-selection promotion statements require additional accounting. Unknown inherited A4M exposure, reused calibration selection, family dependence or distribution shift leave a production guarantee unqualified. The planned reused-cohort result is explicitly development evidence; the theorem does not repair its provenance.

## 3. Exact decisions and their power cost

At alpha=1/10, tail decisions can use integer arithmetic without beta quantiles or a floating p-value threshold:

`Pr_alpha(K=i) = binom(n,i)*9^(n−i) / 10^n`.

GOOD is equivalent to `19200*sum_(i=0)^k binom(n,i)*9^(n−i) ≤ 10^n`; BAD uses `19200*sum_(i=k)^n binom(n,i)*9^(n−i) < 10^n`. Compute coefficients in exact integers, cache only thresholds for each distinct n, and discard the temporary tails. For n≤4096 these are bounded integers. Probability numbers displayed to a user may be rounded, but masks and decisions come from the exact comparisons. Full count/threshold qualification still costs CPU; the scalar fixture is not a timing forecast for the full table.

With zero observed errors, the one-sided upper endpoint is `U_0(n)=1−s^(1/n)`. Thus even the best possible observed outcome requires

`n ≥ ceil(log(s)/log(1−alpha)) = 94`

to be GOOD. A region with 64 families cannot qualify any view under this procedure, regardless of prediction quality. Approximate U_0 values are .1428 at n=64, .0742 at n=128 and .0378 at n=256; the companion receipt records computed values. With uniformly distributed 4096 calibration families across 16 owners, full-owner regions average 256 families and each 4×4 quarter averages 64. This is a power warning, not an observed corpus count or a guaranteed maximum coverage: actual regions may be imbalanced.

Before generating new labels, counts alone supply an optimistic automatic-request-coverage bound: the fraction of the 160 registered regions with n≥94. The card stops as underpowered if that bound is below .10. It neither increases alpha nor enlarges calibration support after seeing the result. All 160 regions stay in the reporting panel, including n=0; there is no favorable subset denominator.

Exact tail inversion is related to the numerical binomial bound in [Geifman and El-Yaniv (2017), Lemma 3.1](https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf). We do not adopt their adaptive threshold-search procedure or import a theorem about our different region-selection problem.

The separate E consistency check freezes the selected view first and allocates .05/160 to each potential region, with one direction only. It therefore uses multiplier 3200 and requires 77 E families even at zero errors. Passing every accepted region implies its macro risk is ≤.10 under E-independent selection and iid E; those conditions are not automatically true for the reused development cohort. This check avoids interpreting zero bootstrap variance as certainty about a Bernoulli population rate. It adds no fit or label family.

## 4. Why a mean-calibrated residual network can be redundant

For one fixed region and P, suppose a learned predictor produces a constant score t_Vj. Correcting it by the calibration mean residual gives

`t_Vj − mean_i(t_Vj−a_ij) = mean_i a_ij`.

Thus a per-region empirical mean correction exactly becomes the same-label utility table, regardless of the original predictor. A learned uncertainty head is only a distinct hypothesis if it transfers information across regions/populations and survives a stronger table/control at that information level. This card has no evidence for that transfer and spends no fit on it. Learning could eventually improve coverage, but cannot fix inadequate single views or certify an unseen population without assumptions.

A large score margin is not a risk bound: predicted utilities (.99,.01,0) can coexist with true utilities (0,1,0). Conversely equal mean scores can conceal either perfect shared adequacy or irreducible disagreement, as above. A high-confidence mean margin and a low tail risk are different properties.

## 5. Reference changes and fallback accounting

All a_j and d_j depend on P through source truth and projected competitors. Adding one reference can change either ranking while keeping every old coordinate fixed. Without lower bounds on both source and displayed rank margins, there is no general certificate-preserving insertion size. Therefore every certificate binds P's exact roster/history and geometry/tie hashes. Any append retires automatic qualification until explicit recalibration. Coordinate persistence remains intact.

Let z_V indicate automatic selection. When abstention leaves the persistent overview visible, actual utility is

`U_total = mean_V [z_V A_V,J + (1−z_V) A_V,root]`.

Zeroing or dropping abstentions would evaluate a different system. Automatic coverage is `mean_V z_V`. Conditional automatic tail risk is `sum_V z_V p_V,J / sum_V z_V`, undefined when the denominator is zero. Root fallback may have different source coverage and candidate population; score its actual global reference scene. The statistical qualification concerns the selected bank view only, not fallback quality.

Warm abstention transfers no detail scene; automatic acceptance transfers one full owner scene, at least `20*N_c` bytes (uint64 ID plus three FP32 coordinates). A cold overview itself costs at least `16*N_R` bytes for IDs and 2D coordinates. Explicit manual selection of k distinct views costs k complete scene loads; metadata listing three candidates does not perform any of those loads or create a union. All corresponding indexes, producer weights, framing and transient client staging remain additional costs.
