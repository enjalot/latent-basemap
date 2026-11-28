# M2 round 3: finite overlap, eligibility and its limits

Research derivations, October 30, 2026. This is a mathematical note for [the proposed experiment](round3-proposal.md), not a corpus result. All original and revised first/second-round artifacts remain frozen. Real-arithmetic statements below are distinguished from the specified floating-point serving path.

## 1. The address cells are intersections of halfspaces

Let h in R^16 be the frozen standardized feature, and E1,E2 each contain 16 full-dimensional centers, including a fixed zero. A two-token prefix p=(a,b) is chosen by greedy residual assignment. In exact arithmetic, its closed cell is

    V_p = {h : ||h-E1[a]||² <= ||h-E1[u]||² for every u,
                ||h-E1[a]-E2[b]||² <= ||h-E1[a]-E2[v]||² for every v}.

Each inequality is affine in h after the common quadratic term cancels. Thus V_p is a convex polyhedron, possibly empty or lower dimensional. The actual smallest-ID tie rule assigns a boundary to one owner; V_p is a closed relaxation of that owner's cell. Duplicate centers impose no separating facet. A repeated center with a larger ID cannot acquire a distinct greedy-owned population solely through a tie. Active cells have a nonempty training-owned population.

For a candidate p define a normalized violation for every distinct competitor at each stage:

    v_1,u(h;p) = [||h-E1[a]||² - ||h-E1[u]||²] / [2 ||E1[u]-E1[a]||],
    v_2,v(h;p) = [||h-E1[a]-E2[b]||² - ||h-E1[a]-E2[v]||²]
                 / [2 ||E2[v]-E2[b]||],
    delta_p(h) = max(0, all v_1,u, all v_2,v).

Terms with identical centers are omitted. A maximum over no nonzero terms is zero. Each nonconstant affine v has gradient norm one. Therefore delta_p is 1-Lipschitz, nonnegative, and zero on V_p. For any z in V_p,

    delta_p(h) <= ||h-z||, hence delta_p(h) <= dist(h,V_p).

The score is a **lower bound**, not the distance to the cell. For E1={0,2e1,...,2e15}, E2 all zero, V_(0,0) is h_j<=1 for j<=15. At h=(1+epsilon,...,1+epsilon,0), delta=epsilon but the cell distance is sqrt(15)*epsilon. Ranking by maximum facet violation can prefer a corner that is substantially farther than its score suggests. No claim of optimal probing order follows.

This distinction also rules out interpreting delta as a calibrated probability that a cell contains a source neighbor. The geometry concerns h, not 768D source cosine distance or the final displayed coordinate.

## 2. A finite membership rule and a sufficient condition

Let c(x) be the raw greedy two-token owner. Let A be the frozen active-prefix registry. Let gamma(x) be the minimum nonnegative distance from h(x) to a distinct-center bisector along its own two-stage path:

    gamma(x) = min_(stage, competitor)
        [cost(competitor)-cost(winner)]/[2 ||center(competitor)-center(winner)||].

Set gamma=infinity when both stages lack a distinct competitor. A frozen threshold tau enables auxiliary membership only when gamma<=tau. The implementation chooses tau from whole training-margin tie blocks so that at most 25% of A1M rows activate; this is a training incidence choice, not a future population guarantee. If the smallest block already exceeds the allowance, no row activates. The threshold is never updated on arrival.

For the proposed rule T with total detail-membership cap P, define

    S_T(x) = ({c(x)} intersect A)
             union first_(P-1) {p in A, p != c(x)}, ranked by (delta_p(h(x)), p),

where the second term is absent unless the threshold activates x. The minimum experiment fixes P=2. If the raw owner is inactive, it does not consume an actual stored membership; nevertheless only P-1 auxiliaries are permitted. Thus |S_T(x)|<=P. A query with an inactive raw owner selects the global root by default, even if it has an auxiliary membership. All detailed results below concern queries whose raw owner p=c(q) is active.

**Pairwise sufficient condition.** For a reference x and such a query q, x is eligible in q's selected detail view if either c(x)=p, or all three statements hold:

1. ||h(x)-h(q)|| <= rho <= tau;
2. at most P-1 active alternatives to c(x) have delta_s(h(x))<=rho;
3. the actual owner/score arithmetic agrees with the real-arithmetic ordering under discussion.

For the real-arithmetic version, statement 3 is automatic. Proof: h(q) belongs to V_p, so delta_p(h(x))<=rho. When c(x) differs from p, the segment to h(q) reaches a separating boundary of x's own greedy cell, so gamma(x)<=rho. Therefore x activates. Every alternative ranked before p has score <=delta_p<=rho, and condition 2 puts p within the P-1 slots, including all exact-score ties. Hence p belongs to S_T(x).

The crowding condition is sufficient, not necessary: a point may be eligible even when many alternatives satisfy the radius test, because p can still rank early. The tighter measurable condition is simply that p's registered rank is <=P-1 after activation. Do not replace it with an average entropy or nominal code count.

Let alpha_qx be source-top-15 boundary mass, with 0<=alpha<=1 and sum_x alpha=15, including the complete boundary tie set. Let I_qx indicate either same active owner or satisfaction of the three sufficient conditions. Then

    C_selected(q) = (1/15) sum_x alpha_qx 1{p in S_T(x)}
                  >= (1/15) sum_x alpha_qx I_qx.

If every source-neighbor pair meets the sufficient condition, C=1. Without a source-to-h locality assumption or an observed qualifying fraction, the lower bound can be zero. It says nothing by itself about which eligible references the 2D decoder ranks first. A trained decoder must still convert C into recovered mass R, with 1-R=(1-C)+(C-R).

**Numerical qualification.** The actual router uses the canonical FP32 feature and center values, ordered FP64 subtraction/multiplication/sums, and carried FP64 residuals. Its computed squared distances do not define perfectly exact real halfspaces. Finite scalar checks can reveal implementation errors; they cannot certify every future input. If an implementation can establish a score/margin absolute error eta on a specified domain, conservative sufficient conditions use gamma_real+eta<=tau and a separation >2eta between the last admitted and first omitted scores. The radius proof alone does not provide such an eta. The proposed experiment records near-tie cases, checks the specified scalar route, and makes the theorem only for the mathematical idealization; it reports the actual membership directly in corpus metrics.

## 3. Two constructive obstructions

### Arbitrarily close pairs can defeat all two admissible views

Use the valid 16-entry E1 book [0,2e1,...,2e15] and an all-zero 16-entry E2. Consider active prefixes (j,0). Around the junction of the first four cells set

    r = (1-3e, 1-2e, 1-3e, 0,...,0),
    q = (1+2e, 1-3e, 1+3e, 0,...,0),       e>0 small.

For r, the primary cell is 0 and the lowest-violation alternative is 2. For q, the primary is 3 and the lowest-violation alternative is 1. The other positive-axis cells are far away. When both activate,

    S_T(r)={(0,0),(2,0)}, S_T(q)={(3,0),(1,0)},
    S_T(r) intersect S_T(q)=empty, ||h(q)-h(r)||=sqrt(62)*e.

The selected chart excludes r. Even unioning every detail view admissible to q excludes r. Fifteen distinct source-near references in a sufficiently small open neighborhood of r have the same result; one can place all other source references farther away. This is a fixed-codebook routing witness, not a claim that the particular Lloyd recipe will learn this book or that these junctions are common. It respects the mandatory zero, 16D centers, two residual stages and deterministic ties.

At the exact 16-cell junction z=(1,...,1,0), every first-stage alternative has zero violation. If 2<=P<16, deterministic ordering keeps owner 0 and alternatives 1,...,P-1. The arbitrarily close query z+e*e_P owns cell P, omitted by the reference z. Thus increasing a fixed small cap does not establish a universal proximity guarantee. The sufficient condition correctly fails because too many cells compete.

This obstruction differs from the coordinator's [same-population indegree note](../../atlas-overlap-bound.md). That note assumes queries and references are the same finite set, strict displayed distances and no collisions; it does not bound the heldout Q/R benchmark. The witnesses here concern eligibility under this particular finite membership rule and apply before any displayed rank, including heldout Q/R.

### Persistent membership does not enforce a population load ceiling

Suppose a release deterministically maps a canonical vector to a nonempty finite membership set, accepts arbitrarily many new records, and does not use the arrival batch or population to alter membership. Insert more than H records with that same canonical vector. Every one belongs to each same selected chart, so that chart exceeds any proposed fixed H-record cap. If exact duplicate inputs are excluded, a locally stable open ownership region supplies arbitrarily many distinct nearby inputs with the same result.

A hard load cap therefore needs an additional mechanism: refusing arrivals, changing the release, identity-based shards, or population-aware selection. These change a contract or add state. Our cap of two limits **memberships per record**, not maximum chart population, byte payload, neighbor count or insertion lifetime. The training 25% activation quota does not repair this obstruction under population shift.

## 4. Spilling and probing are transposed eligibility relations

Use a common rule S(x) with c(x) in S(x) for active owners. Three operations are distinct:

    selected-view reference spilling: E_spill(q,x)=1{c(q) in S(x)};
    query probing over core-only views: E_probe(q,x)=1{c(x) in S(q)};
    query probing over expanded views: E_both(q,x)=1{S(q) intersect S(x) != empty}.

E_probe(q,x)=E_spill(x,q). Under a symmetric distribution of ordered pairs, the two expected eligibility values agree by swapping the variables. A directed source-kNN distribution need not be symmetric, and heldout queries versus clean references need not share a distribution. Their means can differ. Equality under a special symmetric law would still not imply equal payload, within-view ranks, selection behavior or displayed geometry.

The primary operation is E_spill: the query and every searched reference use one and the same coordinate function y_c(q). A query-side union over core views is an ANN retrieval diagnostic; it is not a single displayed chart. E_both is broader still, costs multiple expanded views, and the preceding disjoint-set witness shows it can also fail with a finite cap.

## 5. Expected union recall requires a joint tie law

For an optional two-view diagnostic, first allocate the original full-reference budget B across the ordered admissible views: floor(B/M) each, the first B mod M views get one extra. Clip each allocation by its eligible size, without redistributing unused slots. Never allocate B to each view.

Let a_jx be reference x's inclusion probability in view j: one inside the strict rank boundary, fractional at the exact boundary, zero outside. Define independent uniform subset lotteries within each view's boundary tie block. Then

    u_x = 1 - product_j (1-a_jx),
    E[R_union] = (1/15) sum_x alpha_qx u_x,
    E[unique candidates] = sum_x u_x,
    E[duplicate slots] = sum_j b_j - sum_x u_x.

Every realization has at most sum_j b_j<=B unique candidates. These formulas use **independent per-view boundary lotteries**; the marginal fractions alone do not imply that independence. If two views each choose one of the same three tied IDs, a particular ID has union inclusion 5/9 under independent choices but only 1/3 under a shared choice. Expected unique count is 5/3 versus 1. The scalar fixture enumerates all nine independent outcomes.

No final cross-view displayed-distance ranking is defined: chart distances have different contexts. The reported diagnostic is the deduplicated union of candidates. Source reranking would be another declared retrieval operation and is absent. The default single-view result, manually selected auxiliary-view result, best-view oracle, core-view probe union, and expanded-view union are separate columns. A greater union R does not establish better default selection or navigation.

## 6. Incidence, load and bytes

Let a_p=P(c(X)=p) for active core owners and s_p=P(p is an auxiliary membership of X). Let q_p=P(query selects p), and q_0 be root-fallback probability. The expanded chart mass is p_p=a_p+s_p. With N references, the exact expectation conditional on fixed distributions is

    E[loaded records for one selected view] = N [q_0 + sum_p q_p p_p].

The total detail incidence is N sum_p p_p=N*mbar. Our T and O controls use identical activation and candidate-availability masks, so their per-record incidence is identical on the same finite population, while the destination p differs. They can have different query-weighted payload. For a realizable membership example with common core masses (.5,.3,.2), activate a mass .25 entirely in core0. Send all auxiliaries to view1 in rule A and view2 in rule B. Expanded masses are (.5,.55,.2) and (.5,.3,.45), both summing to1.25, while query probabilities (.1,.8,.1) give loads .510N and .335N. This witnesses the load implication's failure, not a predicted T/O effect on the corpus.

For iid queries/references with no fallback q_p=a_p, the expression is N sum_p a_p(a_p+s_p). It is generally **not** N sum_p p_p², because the query selects its core owner, not a random auxiliary. If cores and auxiliary arrivals were exactly uniform across K views, mbar=1.25 gives load1.25N/K. This is an illustrative balanced case, not a bound on the actual data or future arrivals. At K=256 it is about4,883 records for1M and488,281 for100M. Codebook compression does not make this a few-thousand-record window at100M.

For a union of selected expanded views, loading cost is L(q)=sum_j |M_j|, while distinct reference population is U(q)=|union_j M_j|. U<=L; duplicated coordinate records and postings still cost L unless explicitly deduplicated before loading, in which case the actual alternative work must be counted. The optional union requires every used chart's coordinates and reference distances, not only B returned IDs.

The proposed eager 2D format costs per reference: uint64 identity8 + root coordinates8 + raw/aux uint16 codes4 + each detail incidence's uint32 posting4 and FP32 coordinate8. Thus bytes=20+12mbar, excluding offset/registry/metadata/search overhead. At mbar1.25 this is35 bytes, at cap2 it is44. A cached h16 adds64 bytes per record. These are independent of the approximately28.51MB weights; a small head does not eliminate corpus placement state.

## 7. Strong control and computation

The SOAR-inspired O control uses the same primary prefix, activation mask, active alternatives and one auxiliary slot. If r is the actual carried primary residual and r_p=h-E1[a]-E2[b] the candidate residual, rank by

    score_O(p)=||r_p||² + <r,r_p>²/||r||²,

with the penalty zero when ||r||²=0, lexicographic prefix ties, and the same carried-subtraction arithmetic. This is the lambda=1 instance of the primary source's orthogonality-amplified assignment. Its analytic identity assumes uniform spherical query directions and fixed residuals; it does not require an optimal primary assignment. We have fixed residuals, but neither that query law nor a link from quantized inner-product error to this source-neighbor/display objective. Our use with two-stage sums and single-view display is an adaptation, to be tested. The lambda=0 nearest-sum rule is also recorded as a zero-head routing diagnostic. [SOAR, Theorem3.1](https://arxiv.org/html/2404.00774v1)

The controls are not algebraically equivalent. In two displayed feature coordinates, take h(x)=(1,0), first-book entries0,(2.1,0),(1,-1.2), remaining entries zero, and a zero second book. The owner is0. In real arithmetic the first alternative has delta=.05 and O score2.42; the second has delta about.14084 and O score1.44. At tau=.2, T therefore chooses the first, O the second. A query at(1.1,0) owns the first and makes T's reference eligible; a query at(1,-.2) owns the second and makes O's reference eligible. Thus neither has a direction-free selected-view dominance claim. The receipt verifies these IDs after serializing all entries to FP32 in full16D/16-entry books.

For T, first-stage costs need16 distances. For each of16 hypothetical first tokens compute16 second-stage costs, for256 more. Their differences yield every prefix score with at most16*15 +16*16*15=4,080 normalized facet-gap evaluations. Precompute the two16x16 center-separation tables; duplicate-center flags avoid division by zero. Total272 full16D distances, versus32 for the core route; recomputing every facet's dot product independently is unnecessary. Squared-distance kernels require48 scalar subtract/multiply/add operations when the initial add-to-zero is counted, so13,056 such scalar operations, plus residual formation, gap arithmetic, maxima, square roots at release construction and comparisons. These FP64 operations are not interchangeable with neural FP32 FLOPs in a timing estimate.

O can reuse the hypothetical residual table and final residual norms, adding at most256 length16 dot products, squares and divisions. It need not compute every facet violation. All arms still need the primary margin for the common activation mask. No source search, QP, arrival graph or other query's embedding is used to assign an auxiliary.

The shared head takes [yhat2,h16,V1[a]_8,V2[b]_8],34 values, through34->128->128->2 with SiLU and a zero-initialized final affine layer, returning y0+sigma*D. Core parameter count is21,250 and two token tables add256, totaling21,506. Linear multiply/add FLOPs are41,984. All T/O/B arms use this exact architecture and initialization. Frozen parent parameters total7,105,042; two books add512 FP32 values, so combined FP32 weights/book storage is28,508,240 bytes. Standardization, center-separation tables, registry and indexing are additional.

Gradients update only the head and tokens. There is no gradient through greedy codes, threshold, alternative ranking or active registry. Equal membership counts do not mean equal positive edge/view distributions. For each source edge (i,j), let J=S(i) intersect S(j); each edge-view event receives weight w_ij/|J| when J is nonempty. This preserves total eligible-edge mass w_ij instead of automatically doubling it for overlap. Different arms can make different unique edges eligible; the main contrast is a complete membership-plus-local-training recipe. Root restriction under each same eligibility set separates filtering from newly learned geometry without another fit.

## 8. Bounded scalar receipt

[round3_checks.py](round3_checks.py) uses only Python's standard library and synthetic vectors. [round3-check-results.json](round3-check-results.json) records two-cell repair, cap2/4/8 junction failure, the disjoint two-view witness, the sqrt(15) lower-bound gap,384 small pair checks, T/O non-equivalence with opposite directional wins, matched incidence with unequal load, eligibility transposition, exact tie-lottery enumeration and state arithmetic. It ran single-threaded with CUDA hidden, nice19 and a256MiB address-space limit. Current-executable peak resident memory is reported from /proc/self/status; ru_maxrss also retains a launcher high-water value and is labeled separately. No source/graph/model arrays or production neural kernels were loaded. These fixtures establish algebraic/implementation examples, not observed corpus effect sizes, frequency, inference parity or serving latency.
