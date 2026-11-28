# M4 round 2 mathematics: complementary views with one deployable choice

This is a prospective finite experiment, not a covering-space theorem. Three independently addressable 3D views share one window's membership. No coordinates or distances are averaged at serving time.

## 1. Three different multiple-map claims

For query i, source-neighbor weights t_ij sum to 15 under the campaign's boundary-tie rule. Let V_c be its fixed owner-window references and A_im(B) the B closest eligible references in view m, with map-boundary ties handled by the same registered fractional rule. Define

`C_i = (1/15) sum_{j in V_c} t_ij`

`R_im(B) = (1/15) sum_j t_ij a_imj(B)`.

Here a is the possibly fractional candidate inclusion weight. Then `R_im≤C_i`, and for every actual one-view policy s,

`1−R_i,s = (1−C_i)+(C_i−R_i,s)`.

Membership is identical in all three views, so C is exactly the same for all policies/banks with the same owner tree. No mixture weight may hide a poorly placed record. A selector can improve retention inside the window; it cannot recover excluded source mass. Conditional retention R/C is undefined at C=0.

Fix one utility for selecting a view:

`U_im = .5 R_im(15) + .3 R_im(250) + .2 R_im(2000)`.

The same selected view is scored at all six campaign budgets. This utility's query oracle `m*=argmax_m U_im` is an upper bound on U for any single-view policy with this bank. It is **not** an upper bound at every individual B: the view maximizing U can lose at one budget. Report per-budget oracle maxima separately and label their six potentially different choices. Candidate unions are another operation entirely; their recall cannot be presented as a view's recall.

The historical multiple-maps t-SNE probability is proportional to

`sum_m pi_im pi_jm / (1+||y_im−y_jm||²)`, with `sum_m pi_im=1`.

Its aggregate similarity can represent a different relation for each pair. That alone supplies neither an out-of-sample function nor one view containing a whole query neighborhood. The proposal changes both the training unit and the serving rule.

## 2. Neighborhood-bundle diversification

For a training anchor i, use all its eligible source-graph positives P_i and three sampled eligible negative targets per positive. Let E_i contain these 4|P_i| original events, target p_ij on positives and zero on negatives. For one view:

`l_im = (1/|E_i|) sum_{(i,j,t) in E_i} BCE(t, clip(q_ijm,1e−7,1−1e−7))`

`q_ijm = 1/(1+||f_cm(h_i)−f_cm(h_j)||²)`.

The graph weight enters as a target, not a second sampler/multiplier. Original-anchor normalization gives equal weight to nonempty anchor bundles; it does not give equal weight to every edge. That choice is intentional: one deployable decision concerns one query's neighborhood. Report both anchor and edge exposure. The clipped BCE has zero derivative in saturated regions; exact collisions can have zero location gradient and remain a qualification case.

Write

`s_tau(l_i) = −tau log[(1/M) sum_m exp(−l_im/tau)]`

`L_D(i) = (1−epsilon) s_tau(l_i) + epsilon (1/M) sum_m l_im`.

For M=3, epsilon=.2 and tau=.1 are frozen, with no development sweep. Stable log-sum-exp evaluates the expression. With `r_im=softmax(−l_i/tau)_m`,

`dL_D/dl_im = (1−epsilon)r_im + epsilon/M`,

so every head receives at least 1/15 of the anchor's gradient coefficient. The coefficients sum to one. Further,

`min_m l_im ≤ s_tau(l_i) ≤ min_m l_im + tau log M`,

and its Hessian in l is `−(diag(r_i)−r_i r_i^T)/tau`, negative semidefinite. This favors specialization and can amplify early differences; the mean-loss floor and initial mean-training phase reduce starvation but prove neither balanced assignments nor useful diversity. Identically initialized heads remain an exact symmetry solution. Use distinct seeded heads, paired identically between independent and diversified banks.

Training the per-edge oracle would instead minimize `sum_e min_m l_e,m`; it obeys

`sum_e min_m l_e,m ≤ min_m sum_e l_e,m`.

The inequality can be strict: each edge can prefer a different map. Bundle selection avoids that particular mismatch. It does not make BCE equivalent to recall, ensure source kNN generalization, or ensure that an input-only selector can predict the winning map.

## 3. Deployable utility regression and its limit

The frozen selector sees `z=[h(x); onehot(c)] in R^80`, not query-to-reference distances or source truth. Its 80→64→3 MLP predicts sigmoid utilities `u_hat_m(z)`. Train with mean squared error against all three measured training-only U labels. The output layer has no cross-view normalization: these are utility estimates, not membership probabilities.

Let m0(c) be the single view with highest mean utility on selector-training queries in window c; smallest ID breaks ties. Let a=argmax_m u_hat_m(z). Serve a if `u_hat_a−u_hat_m0>.01`; otherwise serve m0. Empty calibration windows fall back to m=0 with a flag. This deterministic rule freezes into the release. It changes no canonical coordinates.

If on a query `max_m |u_hat_m−U_m|≤eta`, the regret to its utility oracle is at most `2 eta + .01`. Proof: the served choice has predicted utility within .01 of the predicted maximum, and each of the two comparisons to true utility contributes at most eta. Without the fallback, the .01 term vanishes. Consequently expected regret is at most `2 sqrt(E sum_m (u_hat_m−U_m)^2)+.01` when that expectation describes the serving distribution. Training or validation MSE does not certify this under a changed reference population.

Even infinite data cannot remove missing information. With Z denoting the available selector features, the irreducible gap between an oracle and the best Z-measurable rule is

`E[max_m U_m] − E[max_m E(U_m|Z)] ≥ 0`.

Two equally likely cases with identical Z and utility vectors (1,0) and (0,1) give oracle utility 1 but every input-only selector at most .5. This invalidates a universal oracle-to-policy transfer claim, not multiple views themselves. A 64D hidden bottleneck, unobserved user intent or changed reference density can create analogous uncertainty. A larger selector cannot reconstruct information absent from Z.

Reference changes matter even with perfect canonical stability. A fixed query has two source neighbors n1,n2. In view 1 their radii are 1,2 and a source-distant distractor has radius 3; in view 2 the radii are 1,3 with that distractor at 2. At B=2 recalls are (1,.5). Add two source-distant records at radii .1,.2 in view 1 and 10,11 in view 2. Source truth and old coordinates are unchanged, but recalls become (0,.5): the strict best view flips. A population-independent policy returns the same view in both populations and cannot be optimal in both. The density ladder tests robustness; it supplies no guarantee for arbitrary insertions.

## 4. Constructive failure cases and invariances

**Pair oracle and union versus one map.** Put query q at zero. There are three source neighbors n1,n2,n3 and at least two source-distant distractors. In view m, put nm at radius 1, both distractors at radii 2 and 3, and the other two neighbors at radii 100 and 101. At B=3, every individual map retrieves exactly one of the three source neighbors. Any single-view policy and its oracle have recall 1/3. Taking the closest one from each map uses only three candidates total and retrieves all three. This is a valid finite-coordinate counterexample; it does not assert that its rankings are jointly optimal for all queries. A union win is not evidence of a deployable displayed-view win.

**Coordinate differences are not relation diversity.** Independently translating, rotating/reflection-transforming and positively scaling a complete view preserves every within-view Euclidean rank. Three wildly different coordinate arrays can have identical error sets. Measure complementarity of recovered source-neighbor mass and query utility, not coordinate variance, view entropy or a raw coordinate seam score. Uniform scale preserves ranks but changes the fixed-kernel training objective.

**Shared bottleneck.** If h(x)=h(x') and both have the same owner, every deterministic head and selector gives identical outputs on them. Several heads cannot recover a source distinction discarded by h. This also limits the comparison to the frozen common body, rather than proving independent end-to-end banks ineffective.

**Boundary and density.** All views inherit the owner tree's source-neighbor exclusions and imbalance under future populations. K=16 balances training records only; it does not bound serving payload, improve C by view selection, or support a 100M-scale loading claim.

**Selection discontinuity.** The selected-view coordinate is not a single globally smooth map: it has discrete view identity. Each named f_cm is persistent; querying a different record can choose a different view. Once the viewer enters a named view, panning does not reselect it per visible record. A root-selected record can switch discretely to another canonical map. No homeomorphism, covering, holonomy or common camera frame is claimed.

## 5. Arithmetic and capacity control

For a dense a→b→d head, parameters are `(a+1)b+(b+1)d`, MACs are `ab+bd`. At a=64,d=3:

* Three width-128 heads: 26,121 parameters and 25,728 MACs per window when all three run.
* One width-384 head: 26,115 parameters and 25,728 MACs.

Thus across 16 windows the three-head bank has only 96 more parameters before adding its selector. At selected-view inference it activates one narrow head; at insertion all three coordinates must be computed if complete caches are promised. Dense-operation counts omit activation, dispatch, memory movement, indexing and loading. Actual timing must include those costs.

The common small residual body is `768→1024→768→(768→768 residual)×2→1024→d`; only its final-up activation uses SiLU for the new d=64 body. With bias in each dense layer, g0 at d=2 has 3,545,346 parameters/3,540,992 MACs; h64 has 3,608,896/3,604,480. A 80→64→3 selector has 5,379/5,312. No normalization depends on the arrival batch.

For one selected view, total dense forward FLOPs are `2(3,540,992+3,604,480+8,576+5,312)=14,318,720`, excluding preprocessing. The complete bank has 7,577,557 parameters (30,310,228 FP32 bytes). Materializing all three without selection costs 14,342,400 dense FLOPs. The one-wide-head model has 7,572,082 parameters and the same 14,342,400 dense FLOPs. A linear selector uses 243 parameters and 240 MACs and is a cheap required selection control, not another geometry fit.

Columnar persistent cache lower bounds per record are 8-byte ID + 8-byte root + 4-byte owner + 36-byte triple 3D coordinates = 56 bytes; the wide single-view cache uses 32 bytes. With shared membership postings, loading one view needs 20|V_c| bytes (ID plus 3D coordinate), all three together need 44|V_c| bytes if IDs are shared, or 60|V_c| if loaded as independent complete payloads. These counts omit indexes, metadata, allocator/storage framing and uncertainty. They are not service memory predictions.
