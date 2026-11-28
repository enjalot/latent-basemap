# M2 R4 mathematics: where variable address depth helps, and where it cannot

October 30, 2026. All claims below are derived for the stated idealization unless explicitly described as registered finite arithmetic. No corpus/model/graph arrays were opened. This complements [the proposal](round4-proposal.md); the tiny check is algebra, not evidence of corpus utility.

## 1. A stopped residual path is a complete partition

Fix six books E_l in R^(4x16), each with E_l[0]=0. Starting at h, choose the smallest-ID nearest center at stage l and subtract it from the carried residual. For real arithmetic, c_l=argmin_b ||h−sum_(j<l)E_j[c_j]−E_l[b]||². Numerical routing uses the R2 revised FP32 serialization/ordered FP64 carried-residual contract, not an independently summed reconstruction. Define node IDs recursively: root 0; children of node v are4v+1,...,4v+4. Depth6 has at most4^6=4,096 leaves, and the complete tree has(4^7−1)/3=5,461 nodes, IDs0,...,5460. uint16 suffices for a node ID.

A frontier F is the leaf set of a rooted subtree whose every internal node has all four children. Before release, the stop bit is fixed for each reachable node. A record walks until the first stop or depth 6. Consequently every finite valid input reaches exactly one frontier leaf. Future records need no training-population membership to be routed. The path has at most six stages,24 center distances and six residual subtractions. Routing alone defines cells; it does not establish source metric preservation.

Complete splitting is important. If an unsupported child were silently assigned to its parent while siblings used child views, the resulting default candidate sets could overlap in ways that invalidate the disjoint-leaf payload calculation. This proposal instead permits a split only when all four children pass the training support rule. The parent stays terminal otherwise. The cost is that one weak child can block refinement for three strong ones.

For any such finite frontier, sum_(p in F)4^(−depth(p))=1. Start with root mass1 and replace each split node's4^(−d) by four copies4^(−d−1). Thus stopped paths are prefix-free and need no per-record stop symbol if the decoder knows the release frontier. A2-bit symbol encoding has length2d, so under a distribution pi over leaves, H_2(pi)<=2 E_pi[d]. This follows directly from nonnegative KL to q_p=4^(−d): D_KL(pi||q)=2 E[d]−H_2(pi)>=0. It does not say our tree attains minimum expected length. The actual random-access layout uses a uint16 node ID per record, so it saves **no address bytes** over a fixed-depth uint16 field; the shorter length is a possible wire-code property, not a measured storage saving.

An average-depth penalty alone does not bound resident view capacity. Keep three root children terminal at depth 1 and fully expand the fourth to depth 6. This complete frontier has 3+4^5=1,027 leaves. Put total probability.8 on the three shallow leaves and.2 across the 1,024 deep leaves. Mean depth is only.8+6*.2=2, despite exceeding the 256-leaf budget by a factor greater than four. On1M training rows, approximately 195 rows per deep leaf can even pass the row minimum; edge/family support remains separate. Rare occupied addresses can therefore consume much more registry/index state than mean active computation suggests. This is why K, W and maximum depth are independently bounded.

## 2. Four resource and supervision functionals

Use N training rows. For each candidate node p record n_p, residual squared error D_p=sum_(i in p)||r_depth(p)(i)||², and G_p=sum_(i<j, both in p)w_ij from the retained positive source graph. Include all rows in n and D, including graph isolates. Let G_root>0; no positive graph mass is an invalid graph input for this scientific question, not a cue to invent edges.

For a frontier F define:

- K(F)=|F|, the number of selected leaves; total named views are K+1 including the root unless the root is itself the only leaf.
- W(F)=sum_p n_p depth(p), training stage work; mean stage count W/N.
- S(F)=sum_p n_p², an exact integer collision/payload statistic.
- C_graph(F)=sum_p G_p/G_root, retained **weighted training graph** mass.

Residual distortion is D(F)=sum_p D_p. G is an approximate supervised graph asset, not exhaustive heldout source-top15 truth. C_graph is neither that benchmark's C nor its R. It merely supplies the frozen allocation objective.

Replacing leaf p by its four children changes these quantities by

    Delta K = 3
    Delta W = n_p
    Delta S = sum_b n_pb² − n_p² = −2 sum_(a<b) n_pa n_pb <= 0
    Delta G = sum_b G_pb − G_p = − crossing_graph_weight_at_p <= 0.

With the zero center available at the next stage, ideal residual distortion cannot increase for any row, hence Delta D<=0. More refinement reduces this distortion and payload, increases work/state, and can only remove within-leaf source edges relative to its own ancestor partition. It cannot raise eligibility by merely splitting the same cell. An adaptive frontier can improve coverage at a comparable global payload only by **reallocating** where it refines versus where it coarsens. Different frontiers may be incomparable under inclusion.

These equations are mathematical identities for exact sums. Production count constraints use exact uint64 sums; weighted and residual statistics use the bound ordered FP64 path. The implementation does not claim a real-number optimum from rounded weights or costs. Compute actual graph-cut mass directly on the chosen frontier for its receipt, with the same sorted-edge accumulation order; small arithmetic discrepancies between alternative sum decompositions are reported, not converted into a new tie threshold.

The three simultaneous constraints need not force U4. A count-level witness starts with 256 depth 4 leaves on N=1,000,000 rows. One depth 3 parent's four leaves have counts400,000/1,000/1,000/1,000; a different depth 4 leaf has 100,000 rows; the other251 leaves share497,000 rows. Coarsen the first group and split the 100,000-row leaf into four25,000-row leaves at depth 5. K stays256, W falls from 4,000,000 to 3,697,000, and S falls by 5,094,000,000. The maximum selected depth increases from 4 to 5. All listed counts can exceed the row support minimum; actual edge/family support must still qualify. This witnesses resource feasibility for an abstract supported tree, not a learned-book result. Conversely, on a perfectly balanced complete tree, these constraints can leave no beneficial reallocation; a null is expected there.

## 3. Finite constrained allocation without an optimizer promise

U4 is the maximal complete supported subtree truncated at depth 4. Let K0=K(U4)<=256, W0=W(U4)<=4N and S0=S(U4). Every adaptive frontier must satisfy **all** exact training constraints:

    K(F)<=K0, W(F)<=W0, S(F)<=S0, max_depth(F)<=6.

Use the same full six-book supported candidate tree for A and D. For each fixed nonnegative triple(lambda,mu,nu), define additive leaf costs

    a_p = −G_p/G_root + lambda*n_p²/N² + mu*n_p*depth(p)/N + nu
    d_p =  D_p/D_root + lambda*n_p²/N² + mu*n_p*depth(p)/N + nu.

If D_root=0, use zero for its distortion term. At a node that cannot split, its best cost is its leaf cost. Otherwise

    J(p)=min(cost(p), J(p0)+J(p1)+J(p2)+J(p3)).

An induction over depth proves exact minimization of this additive objective in real arithmetic. It uses O(number_of_nodes) time and O(number_of_nodes) scratch for a single triple; graph weights can be summed into G_p because whether an edge survives depends only on both endpoints ending in the same leaf. No edge-dependent interaction remains across chosen leaves.

We use this elementary recurrence, not the generalized BFOS algorithm's full convex-hull sequence. The primary paper provides both approaches. Its monotonic two-functional theorem must not be applied verbatim to our multi-penalty objective: −G and W increase with refinement, while S decreases. The recurrence only needs additive leaf costs. See [primary sources](round4-sources.md).

The registered grids are lambda in {0} union {2^k:k=−8,...,23}, and mu,nu in {0} union {2^k:k=−16,...,0}. There are33*18*18=10,692 triples. Run both objectives, pool their resulting frontiers, add U4, deduplicate, then filter by the integer constraints. Both A and D select from this **identical finite feasible pool**. A maximizes stored sum G_p; D minimizes stored sum D_p. Ties then choose smaller S,W,K and lexicographically smaller ascending leaf-ID tuple. U4 guarantees feasibility even if the grid misses every other useful candidate. Before comparing outcomes publish generator-specific and pooled candidate counts, unique/feasible counts and whether either policy collapsed to U4. D receives graph information through the common support test and the source-aware candidate generator; it is not a graph-blind system. The A/D comparison isolates the final selection criterion within shared candidate options, not availability of source supervision.

Production converts exact n_p² and n_p*depth(p) to FP64, divides by FP64 N²/N, multiplies each penalty, and evaluates ((base+lambda_term)+mu_term)+nu. It computes the four-child sum by starting at positive zero and adding child 0,...,child 3 in order. It uses strict comparisons; exact equal DP costs choose the terminal node. Freeze those code and platform hashes. Each selected frontier receives an independent direct count audit. Numerical arithmetic can change which close candidate wins; the release stores the resulting immutable bits. The stated optimum is an ideal recurrence result, not a global numerical certification.

Two grids require at most2*10,692*5,461=116,778,024 node visits, before frontier extraction and exact audits. Stream one DP at a time; retaining every candidate's full per-record membership is unnecessary. At most683 bytes suffice for a dense stop bitmap; hashed candidate summaries, not millions of population copies, are retained.

**Unsupported Pareto points remain a limitation even with every multiplier.** Three legal nested tree sizes can have resource r=0,1,2 and loss3,2.5,0. With a hard cap r<=1, the middle point is optimal. To minimize loss+lambda*r, however, the middle needs lambda<=.5 to beat r0 and lambda>=2.5 to beat r2, an impossibility. Such decreasing node losses can arise from small first-stage and larger later-stage refinement gains. A finite grid adds further approximation. Time sharing of frontiers could convexify an average coding objective but would change the persistent address contract; it is absent. A null A/D result can be an allocation-search limitation, not a theorem against variable depth.

## 4. Payload is a different rate from code length

For a frozen reference population R with leaf counts m_p and an empirical query selection frequency q_p, mean **physically loaded** rows are exactly

    sum_p q_p*m_p.

For independent query/reference draws from the same leaf distribution pi, its expectation is N_ref*sum_p pi_p². Hence at mostK nonempty leaves imply expected load>=N_ref/K. This is a conditional same-distribution expectation, not a deterministic ceiling, and not a bound we assert for the actual clean heldout Q/R panel without that assumption. If query and reference distributions differ, the expression is N_ref sum_p q_p r_p, which need not have that lower bound. Self and family masking can change eligible counts; physically loaded rows are reported before those exclusions.

The training statistic S/N equals the self-inclusive load when uniformly selecting one of those same N training rows as query. Its registered bound is exact only for that finite training population. It does not impose a heldout mean or p95 limit, much less a future hard load cap. With K<=256 the favorable equal-mass illustration at 100M is already390,625 rows per selected leaf. Variable depths at the same K do not create additional uniform resolution. They may reduce unusually large payloads or protect coherent regions, while spending depth elsewhere.

A direct overload obstruction needs no probability: repeatedly insert an identical canonical x. Fixed weights, books and stop bits route every copy to the same leaf. The population payload of that leaf grows without bound although the per-point routing work stays bounded. Distinct stable IDs do not authorize hash-based scattering, and the rule never uses IDs to alter geometry. Versioned rebuilding can change a later release, but is not same-release insertion invariance.

Shannon entropy controls average code length; collision probability controls iid selected-view load. Neither contains source-neighbor labels. Even an entropy-balanced optimal code can cut every true neighbor pair if h puts such pairs on opposite sides of a boundary.

## 5. Distortion versus source-edge preservation: constructive separation

Take a complete depth 2 four-way tree with equal mass in its16 terminal cells. Consider frontiers that split the root and exactly one of its four children. Each has K=7, mean depth 1.25 and S/N²=13/64. Thus those three resource measures agree exactly.

One child can have a larger quantization-error reduction from its split while carrying more graph edges across the four grandchildren. Another can have a smaller error reduction and almost no crossing source edges. Distortion-minimizing allocation chooses the former; source-edge-aware allocation chooses the latter. The scalar fixture makes this concrete using16D, six zero-anchored books,32 synthetic rows and positive graph weights. The first book is [0,4,8,12] on coordinate 0; the second is [0,1,2,3] on coordinate 1; books3–6 are zero. In child 0, coordinate 1 values are0,1,2,3; elsewhere they are−.49,.51,1.51,2.51. Splitting child 0 improves average residual error by 3.5 versus2.03 elsewhere. Positive within-grandchild edges plus 4/1/2/3 crossing edges in children 0/1/2/3 respectively make child 1 the unique least-cut choice. The graph fixture is an allocation-objective example, not a generated corpus neighbor graph or a claim that Lloyd will learn these books. Support minima can be supplied by replication with within-cell distinct families/edges, but the fixture itself does not pretend to run those minima.

A heldout failure is simpler and independent of graph optimization. Put mandatory-zero first-book centers at 0,2,10,20 on one coordinate and all later centers at zero. Let q=1+epsilon and 15 source-near references lie just below1−epsilon; place all other source references farther away. A frontier separating the first two owners excludes all 15, at arbitrarily small h distance. Refining those owners cannot repair the cut. Coarsening to the common root can recover eligibility while increasing payload. This is a legal fixed-book/source-feature witness; it makes no assertion about the frequency or learnability of the fixture. If h is unrelated to source distance, no nontrivial source-neighbor guarantee follows from quantization error at all.

## 6. Persistence, versioning and exact evaluation

For release v, let L_v(x) be the first stop on the deterministic path and y_v(x)=f0_2(x). Both are pointwise functions of x and frozen assets. For any insertion sequence and any unchanged canonical x, L_v and y_v are unchanged, assuming the qualified arithmetic. Reference postings and their population revision grow; no count feeds back into L_v. A new frontier v+1 may stop at a different node for the same x. The release ID must change, old manifests remain addressable, and migration is explicit. Freezing stop bits proves persistence, not bounded load, source preservation or fair computation across populations.

Use the exact evaluation binding in [R3 revised](round3-revised.md#bound-evaluation-masks-and-displayed-distance-arithmetic): base E(q,x), registered complete source15 mass alpha summing15, canonical root coordinates, and promoted componentwise FP64 displayed squared distance. For a leaf p, M(q,p)={x:E(q,x),L_v(x)=p}; source targets are not recomputed inside p. C(q)=sum_x alpha_qx 1[x in M]/15. Fractional R_B applies the registered clipped budget and map tie arithmetic on M. Then 0<=R_B<=C<=1 and 1−R_B=(1−C)+(C−R_B).

No candidate union, alternative-view oracle or local decoder is present in R4. The comparison can establish a different filter/window, or better restricted-root recovery, while every coordinate is unchanged. It cannot establish improved coordinate geometry. Root-to-leaf same-record displacement is exactly zero under the same cached coordinate bits, but visibility and neighbor turnover remain substantial; sibling correspondence is absent. The no-motion property is not seamless spatial navigation.

## 7. Tiny scalar receipt

[round4_checks.py](round4_checks.py) and [round4-check-results.json](round4-check-results.json) check17 complete frontiers,128 exact-rational DP/brute-force comparisons, Kraft sums, split-count identities, the equal-resource graph/distortion choice, a nontrivial U4-budget-feasible frontier, the unsupported-Pareto point, and insertion-order independence for a scalar route. They use 32 synthetic 16D rows and 26 invented positive edges, with no corpus or model arrays. They do not execute the production support minima or validate source-top15 utility, codebook learnability, kernel parity or latency. The run uses only the Python standard library, nice 19, one thread, hidden CUDA and a256MiB address-space cap.
