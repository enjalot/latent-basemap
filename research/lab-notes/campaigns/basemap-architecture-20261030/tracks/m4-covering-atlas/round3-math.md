# M4 round 3 mathematics: one scene for a population-defined region

October 30, 2026. These are proposed definitions and derivations, not corpus results. The coordinate bank, point predictor, owner partition and source/map tie contracts come from the frozen [round 2 revision](round2-revised.md). This note does not alter them.

## 1. The two gaps an oracle can expose

Fix a reference population P, a finite heldout query cohort Q_V for a registered region V, legal complete views j in {0,1,2}, and nonnegative weights w_q summing to one. Each a_qj is the measured utility of query q in the complete view j against P:

`a_qj = .5 R_qj(15) + .3 R_qj(250) + .2 R_qj(2000)`.

Membership, source truth, weights and tie rules are identical across policies. A region policy returns one j_hat for every q in this region. Define

`A_j = sum_q w_q a_qj`,
`O_point = sum_q w_q max_j a_qj`,
`O_region = max_j A_j`,
`A_policy = A_j_hat`.

Then, exactly,

`O_point − A_policy = (O_point − O_region) + (O_region − A_policy)`.

The first nonnegative term is within-region preference heterogeneity; the second is regret of the actual region selector. The equality requires no distributional or learning assumption. It fails as an interpretation if the oracle is given different membership, budget, source truth or query weights. The point oracle can change maps per query and cannot supply a single scene for V. No candidate union occurs in any term.

For positive-weight queries, heterogeneity is zero exactly when at least one map maximizes a_qj for every such query, allowing ties. Indeed, choose a region maximizer j*. The difference is a sum of nonnegative gaps `max_j a_qj−a_qj*`, so zero requires every positive-weight summand to vanish. Half the queries with utilities (1,0,0), half with (0,1,0), give O_point=1, O_region=.5. Even a perfect region selector cannot close that .5 gap without changing the one-scene contract. Report both gaps rather than giving all point-oracle headroom to selector research.

This decomposition was suggested by the coordinator; the definitions, equality conditions and fixtures here make its scope explicit. It is unrelated to a same-population geometric indegree ceiling, which is not applied to the primary heldout Q/reference P benchmark.

## 2. When the fixed pooling control is already optimal

Let Z denote the frozen per-record information used by the existing point utility predictor u_j(Z). For a region V, suppose (i) the serving query distribution conditional on V matches the reference population distribution summarized in V, and (ii) `E[a_qj | Z,V,P] = u_j(Z)` for every legal j. This second condition includes all dependence of retrieval utility on the reference population; ordinary point calibration at one density does not establish it.

Under these assumptions, the tower property gives

`E[a_qj | V,P] = E[u_j(Z) | V,P]`.

Thus choosing the largest regional mean prediction is Bayes optimal for expected regional utility. A set encoder cannot improve its population-limit decision using the same information. Finite reference sampling adds estimation error; conditional miscalibration, a changed query/reference mixture, and interactions missing from u may violate the assumptions. These are reasons to test context-dependent correction, not guaranteed sources of improvement.

The stronger fixed control adds a constant owner/view residual estimated on the exact region-training targets: `b_cj = clip(mean_V(A_Vj−v_Vj),−.25,.25)`, where v is pooled point prediction. Its prediction is `clip(v_Vj+b_cj,0,1)`. This is the closed-form least-squares constant residual before final output clipping. It is not claimed to optimize the clipped decision or every possible fixed rule.

A separate strong registry-only control stores the three empirical training utilities for every supported grid rectangle. It uses the same regional target information as the neural fits and can directly memorize the finite region identities. This table is mandatory: an improvement over owner-constant m0 alone would not show a need for either population summaries or a set encoder. Also evaluate the learned selector with its training-reference summary held fixed while the rectangle changes; comparing this frozen-summary policy with the live-summary policy isolates the value of the declared current population at fixed learned weights.

For any nonempty supported region, suppose `max_j |A_j−Ahat_j|≤epsilon`. The registered policy takes the predicted maximizer unless its advantage over m0 is at most delta=.01, in which case it uses m0. Its predicted utility is within delta of the maximum, so

`O_region−A_policy ≤ 2 epsilon + delta`.

For output-averaged regional MSE, Jensen and the Euclidean norm give expected regret at most `2 sqrt(3 MSE)+delta`, on the distribution defining that MSE. There is no claim of such an error bound on heldout regions. NO_FIT_OWNER, EMPTY_REGION and invalid-index fallbacks are outside this bound; their mass and outcomes remain in service reports.

## 3. Exactly mergeable bounded summaries

Each owner has a frozen 8×8 grid, constructed from seven strictly increasing training quantiles on each overview axis. Intervals are left-open/right-closed, except the first includes negative infinity; the last includes positive infinity. A reference belongs to exactly one owner and one cell. New references do not change thresholds.

For h in R^64, let R be a frozen seeded 16×64 matrix with entries ±1/8 and set r=tanh(Rh). Let u in [0,1]^3 be the frozen point utility prediction. Quantize

`q_l = round_to_even(32767 r_l)`,
`v_j = round_to_even(65535 u_j)`.

Store in each cell `(n, sum q[16], sum q²[16], sum v[3])`. This requires 288 bytes: one uint64, 16 int64 sums, 16 int64 square sums, and three uint64 utility sums. Addition is associative and commutative in integer arithmetic before overflow; therefore arbitrary shard/order merges reproduce the same summary of a disjoint ID roster. This does not deduplicate repeated IDs: the existing ID index must enforce one insertion per reference. Nor does it make per-record floating computation hardware independent. The release pins that arithmetic, quantization and input preprocessing.

With the explicit population cap N≤100,000,000, the largest square sum is `N*32767²=107367628900000000`, below `2^63−1`. Counts and the remaining sums are smaller. Check before addition; reject overflow or cap violation rather than saturate. Deletes are outside the initial append-only index API; a declared rebuild or exact old-record contribution is necessary.

Decode means and second moments in FP64. For |r|≤1, scalar quantization error e≤1/(2Q), Q=32767. Therefore mean error is at most e, second-moment error at most `2e+e²`, and variance error at most `4e+2e² = 2/Q+1/(2Q²)`. Utility-mean error is at most 1/(2*65535), independent of cell size. These bounds compare the quantized empirical moments with the same empirical population before quantization; they are not sampling or utility prediction bounds.

## 4. The bounded set computation and its invariances

For every nonempty owner cell k, t_k has 39 components: 16 feature means, 16 variances, three utility means, two fixed ordinal cell centers, relative owner mass n_k/N_c, and the binary region mask. Define

`phi:39→32→16`, SiLU then tanh;
`z_owner = sum_k (n_k/N_c) phi(t_k)`;
`z_focus = sum_(k in V) (n_k/N_V) phi(t_k)`;
`context = [onehot(c):16; normalized grid bounds:4; N_V/N_c:1]`;
`rho:53→32→3`, SiLU then linear;
`Ahat = clip(v_focus + .25*tanh(rho([z_focus,z_owner,context])),0,1)`.

There are 1,808 phi parameters and 1,827 rho parameters, totaling 3,635. A 64-cell request uses at most 114,432 dense MACs, excluding activations and pooling. Empty cells contribute zero weight; both architectures receive their fixed slot identity and mask. The comparison MLP takes the same full 64×39 array in canonical grid order plus the same 21 context values: 2517→32→3, totaling 80,675 parameters and 80,640 MACs.

Training uses raw prediction `a_raw=v+.25*tanh(l)` before final clipping. For a batch of B regions, the derivative of mean MSE with respect to logit l_ij is `(2/(3B))*(a_raw_ij−A_ij)*.25*(1−tanh(l_ij)^2)`. Ordinary chain rule reaches rho and phi only. Frozen summaries and the entire producer receive no gradient. This bypasses a possible dead gradient from clipping; serving still clips to [0,1]. Since true A is in [0,1], serving clipping cannot increase squared prediction error. A zero-initialized final linear layer makes the initial policy reproduce fixed raw pooling, without asserting identical hidden initialization across different shapes.

The set expression is invariant to cell enumeration order in exact arithmetic, because each token and weight moves together. Production evaluates cells in canonical order for reproducible floating reductions. It is not invariant to moving data between cells, changing the grid, or splitting a cell: nonlinear phi need not commute with aggregation. The grid center is part of each token, so there is no claimed spatial translation, rotation or gauge invariance.

The dense comparator first orders the same cell records by their frozen IDs, so its service output also does not depend on arrival or serialization order. Set pooling is therefore a sharing/regularization choice here, not the only way to satisfy the persistence contract.

If every cell's integer counts and sums are multiplied by the same positive integer, all consumed moments and relative masses are unchanged; the selector is exactly replication invariant in real arithmetic. Absolute N_R,N_c,N_V are returned as service/cost metadata but are not neural inputs. This avoids an unconstrained learned coefficient on a globally constant training density. It also means the mechanism cannot respond to a pure reference-count change with unchanged composition. This is a composition-conditioned region selector, not a learned density correction. Larger clean reference panels test robustness, not a theorem of density adaptation.

The architecture borrows the invariant pooling pattern from [Deep Sets](https://proceedings.neurips.cc/paper_files/paper/2017/file/f22e4747da1aa27e363d86d40ff442fe-Paper.pdf). Its fixed finite summaries and small latent width supply no universality guarantee. The scalar continuous-set results of [Wagstaff et al.](https://proceedings.mlr.press/v97/wagstaff19a/wagstaff19a.pdf) warn against such a claim; their cardinality theorem is not directly a dimensional lower bound for this constrained grid domain with side information.

## 5. Constructive missing-information failure

Consider source query q=(0,0,0), its source-nearest reference n=(1,0,0), and distractors A=(0,10,0), B=(0,0,10), with ordinary Euclidean source distance. Compare populations P_A={n,A} and P_B={n,B}. Use one owner and one occupied grid cell. Let all retained projection features depend only on x1, and let the frozen point utility predictor be constant (.5,.5,.5). This is realizable even for a fixed nonzero 16×64 projection: choose independent v2,v3 in its kernel and v1 outside that kernel, and let `h=x1*v1+x2*v2+x3*v3`. Then Rh depends only on x1 while h still retains all three source coordinates on this span. Both populations have exactly the same cell count, quantized moments, utility sums, global counts, mask and context.

Define three fixed displayed maps in R^3 by

`f0(x)=(20*x1+x2+10*x3,0,0)`,
`f1(x)=(20*x1+10*x2+x3,0,0)`,
`f2(x)=(30*x1+x2+2*x3,0,0)`.

At B1, f0 has recall 0 on P_A and 1 on P_B; f1 has recall 1 on P_A and 0 on P_B; f2 has recall 0 on both. Each displayed query/reference population is collision-free and has no nearest-distance ties. Thus the best complete view changes, while any deterministic summary-based selector must return the same ID. Its average regret over equally likely populations is at least .5. Allowing randomized selection cannot improve that optimum. This is a nearest-neighbor counterexample with a deliberately small k=1 contract, not a claimed B15 result on the corpus. It proves missing information can matter even with an ideal optimizer. A suitable h and projection can realize the discarded directions; it is not an assertion about the fitted R2 h.

These linear coordinate functions can also be expressed by the specified SiLU heads, since `SiLU(t)−SiLU(−t)=t`; the constant utility predictor uses zero output weights and zero sigmoid logits. The construction targets summary information loss, rather than relying on a model family incapable of expressing the maps.

Even retaining the first two moments of every projected feature cannot identify a population: quantized scalar sets `[-15000,-15000,15000,15000]` and `[-21000,-3000,3000,21000]` have equal count, sum zero and square sum 900,000,000. Their higher moments and modal structure differ. Attention over these identical cell summaries cannot reconstruct the difference. This is why adding an attention block is not a mandatory control in the bounded card.

Other missing information remains: source-neighbor identities, query intent, source competitors outside the selected owner, and within-cell arrangements. Including every owner cell rather than only focus cells gives the learner owner-level distractor context, but does not remove those limitations.

## 6. Additional finite checks and their scope

The companion stdlib script checks the exact oracle decomposition, its equality case, the opposite-best-view construction, moment aliasing, integer merge order, quantization bounds, replication invariance, 1,296 possible grid rectangles per owner, parameter/MAC/storage arithmetic and overflow margin. It fits nothing, reads no corpus and establishes no generalization, timing or tensor-gradient result.
