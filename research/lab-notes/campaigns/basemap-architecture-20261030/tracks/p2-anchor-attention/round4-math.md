# P2 R4 — source-memory attention and its full-value control

All statements below concern real arithmetic unless a numerical release path is named. Input x is the canonical row vector in R768. There are32 frozen source anchors U:[32,768] and16 externally defined chart IDs. No variable here is another arriving record.

## 1. A compact relation bank

Set s=4xU^T:[32]. Let C=UU^T:[32,32], and fix a signed projection R:[32,16] with entries±1/4. Freeze E=CR:[32,16]. For a requested chart j, form

`T_i(x,j)=E_i+s_i a+s_i^2 b+e_j`,

with trainable a,b:[16] and e:[16,16]. E contains a compact sketch of anchor-to-anchor inner products; s contains query-to-anchor inner products. These are neither neighbor labels nor output coordinates. E can be produced before serving and is never recomputed from an arriving batch.

The full tensor T is a deterministic function of only s and j. Its source Jacobian has rank at most32. More explicitly,

`dT_i = 4 (dx U_i^T) (a+2s_i b)`.

All source gradients through this relation branch therefore lie in span(U^T). A complicated mixer cannot recover the orthogonal complement from these tokens. This is a major difference from R2's injective full-source bank. The eventual raw-source gate below bypasses this restriction for the complete output, but does not make the attention branch itself full-source.

## 2. Candidate A: dynamic relation mixing plus raw-value gating

For N=LN1(T), form two attention heads with eight-dimensional Q/K/V:

`Q_h=N W_Qh+b_Qh, K_h=N W_Kh+b_Kh, V_h=N W_Vh+b_Vh`,
`A_h=softmax_rows(Q_h K_h^T/sqrt8)`,
`Z=T+concat_h(A_h V_h) W_O+b_O`,
`T'=Z+SiLU(LN2(Z) W_1+b_1) W_2+b_2`,
`p=mean_rows(T'):[16]`.

Both LayerNorms operate on each16D token with learned scale/offset and population variance epsilon1e-5. W_1:[16,32], W_2:[32,16]. This is a pre-normalized residual self-attention variant inspired by Set Transformer; its normalization placement is not the paper's original post-normalized MAB.

The output retains a raw-value route:

`h=SiLU(x W_h+beta_j):[64]`,
`g=1+[h,p] W_g+eta:[768]`,
`y=(x*g) W_y+delta:[3]`.

Shapes are W_h:[768,64], beta:[16,64], W_g:[80,768], eta:[768], W_y:[768,3], delta:[3]. No p32 is required before the gate or attention. Nevertheless only the h path and raw x route can react to a direction invisible to U.

## 3. The full-bank affine controller folds exactly

Consider a deliberately strong non-attention controller that consumes **every token feature and full x**:

`r=SiLU(x B_x + sum_i T_i B_i + beta_j)`,

where each B_i:[16,rwidth]. Define C_i=a B_i, D_i=b B_i, k=sum_i E_i B_i. Then

`sum_i T_i B_i = s C + (s*s)D + k + e_j sum_i B_i`.

Since s=4xU^T, this is exactly

`r=SiLU(x [B_x+4U^T C] + (s*s)D + zeta_j)`.

Thus a full-information affine/SiLU controller over the flattened512D relation bank has an equivalent implementation using x,32 squared anchor projections and a chart bias. It does not need to materialize T. A free direct parameterization can remove the factorizations tying B_x/C/D/zeta; it contains every such flattened-controller function of the same width. This is a function-class statement: training, initialization and decay are not equivalent after reparameterization.

When b is nonzero and the original controller has free B_x and per-chart beta, the converse is constructive: choose `B_i=(b^T/||b||²) D_i`, then choose B_x to cancel4U^T C and beta_j to cancel the fixed E/e contributions. Thus the direct form does not need a strict expressive advantage over that full-bank controller; it removes redundant computation/parameterization while preserving its functions. If b is constrained to zero, the original bank has no squared-anchor feature and this converse does not apply. Neither direction equates the controller to the subsequent nonlinear attention/FFN block.

The mandatory control **G** uses width72:

`u=SiLU(x B + (s*s)D + zeta_j):[72]`,
`g=1+u V+eta:[768]`,
`y=(x*g) W_y+delta:[3]`,

with B:[768,72], D:[32,72], zeta:[16,72], V:[72,768]. All parameters are free and trained. The raw-value route is intact. Calling72 a bottleneck for all available source information would ignore x in the final multiplication. Conversely, neither model is injective merely because x appears there.

Their complete functions also have finite effective source banks. Expand output m as a base linear term plus each gate feature times a linear source value. A depends on at most64 controller projections,32 anchor projections, and3*(80+1) value projections: **339 linear source measurements** across all chart IDs. G analogously uses at most72+32+3*(72+1)=**323**. These are upper bounds, not measured ranks. They distinguish raw-value access from an injective representation without reviving a narrow32D-only control. A/G still allocate their nonlinear computation differently; near-equal parameter counts do not establish equal function classes.

For initialization only, sample a virtual full-bank controller B_x/B_i and use the exact folding above with the common initial a,b,e and frozen E. Compute the derived initial B,D,zeta in binary64 and round once to binary32; freeze those tensors. This transfers the same E-dependent initial offsets to G rather than denying it the source-memory prior. The virtual tensors are initialization intermediates, not extra trainable parameters or retained serving state. G subsequently trains the free folded coefficients. The candidate/control initial output functions can be made identical by zeroing both outer gate matrices and sharing W_y, despite differing controller/optimization geometry.

## 4. What attention can and cannot compile

For fixed query-independent K/V, `softmax(q K^T)V` is exactly an affine-softmax-affine neural layer; source-prototype distances can likewise give a normalized RBF read. It does not establish a distinct retrieval primitive or a source-neighbor index. If a fixed query reads input-dependent keys, its scores are normalized scalar gates, as established in R1.

Here LN(T(x,j)) changes Q, K and V with x. Only E and frozen model tensors can be cached across records. Replacing the learned attention matrix with a constant changes the function in general. The ordinary attention derivative is

`dL/dell_ik = alpha_ik * [g_i dot (V_k-o_i)]`,

where o_i=sum_k alpha_ik V_k and g_i=dL/do_i. Then `dL/dQ=(dL/dell)K/sqrt8`, `dL/dK=(dL/dell)^T Q/sqrt8`, and `dL/dV=alpha^T g`. These query/key/value paths all depend on the current record. Backpropagation must include them; detaching keys/values is a changed model.

Mean pooling does not make attention magic. For one head before its following nonlinear FFN,

`mean_i sum_k alpha_ik V_k = sum_k bar_alpha_k V_k`,
`bar_alpha_k=(1/32) sum_i alpha_ik`, with sum_k bar_alpha_k=1.

It is normalized gated pooling whose gates were computed from all pair interactions. The joint full-value G receives a complete equivalent encoding of the original token bank and can approximate useful interactions; no finite-width separation in A's favor is proved.

A scalar attention-primitive example T=(x,1), Q=K=V=T, shows why the input-dependent matrix cannot generally be replaced by a fixed linear operator: its mean output at x=-1,0,1 is respectively0, approximately.615529,1, which is not affine. This illustrates the primitive, not an exact scalar specialization of a16D LayerNorm block. Nonlinearity alone does not distinguish attention from G.

For positive finite-feature kernel attention, Katharopoulos et al.'s associative identity is

`out(q)=phi(q)^T M / [phi(q)^T z]`,
`M=sum_i phi(k_i) v_i^T, z=sum_i phi(k_i)`.

Fixed memory permits M/z to be cached. With K(T(x,j)) and V(T(x,j)), these sums depend on x and must be rebuilt for each record. Replacing softmax by the paper's finite ELU+1 kernel changes the model; it is not an exact compilation of softmax. At32 memory slots, an asymptotic long-sequence claim supplies no measured speedup. This cheaper alternative is documented but adds no arm.

## 5. Persistence, symmetries and a constructive failure

A is mathematically invariant to a joint permutation of U's anchor rows and their corresponding E rows, since token operations are equivariant and pooling is symmetric. This permutation is not a negative source-alignment control. G's D rows and virtual initialization blocks must be permuted consistently to represent the same function. Serving uses one immutable row order; real-arithmetic symmetry does not promise byte-identical reassociation.

For an orthogonal source change x'=xQ, U'=UQ, both s and C=UU^T remain identical. Thus the memory tokens have a source-basis-invariant geometric definition. The complete elementwise raw-value gates do **not** thereby become rotation-invariant models or training procedures. Random initialization, elementwise gates and Adam retain their own basis/optimization dependence. The Gram sketch R also depends on named memory indices, although not source axes.

For a frozen U, choose unit x0 and unit v with Uv=0 and v orthogonal to x0. Then

`x_plus=(x0+t v)/sqrt(1+t^2)`,
`x_minus=(x0-t v)/sqrt(1+t^2)`

have identical s, identical relation tokens and identical attention p in every fixed chart. Add orthogonality to the15 common router centroid differences; there are still at least720 ambient dimensions before normalization because768−32−1−15=720. With a strict original routing margin, sufficiently small t retains the same ordered memberships. The complete model may distinguish the pair through h or its raw-value path; the memory branch cannot. This is an ambient construction, not a claim that the corpus occupies every such direction.

Farthest-first anchors also overrepresent geometric extremes relative to frequency. A32-anchor panel can miss a rare useful direction or a dense local distinction even if it covers its finite selection panel well. E's16-column sketch can lose anchor relationships; the dynamic attention does not restore a relationship it was never given. Source similarity is not a semantic label.

There is an exact degenerate relation case: if the32 anchors are orthonormal, C=I and E=R. The purported relation sketch then supplies only the fixed signed slot features. More generally `||E−R||_F≤||C−I||_2 ||R||_F`. This is not a prediction about the real source vectors; it shows that naming the memory source-anchored does not guarantee informative cross-anchor relations. Report Gram dispersion before fitting without choosing new anchors or a new sketch from later quality.

## 6. Counts and cost

| Learned part | A parameters | G parameters |
|---|---:|---:|
| a,b and16 chart embeddings |288|0|
| x→64 plus chart offsets |50,176|0|
| One16D two-head attention/FFN block |2,224|0|
| [h,p]80→768 plus bias |62,208|0|
| x and s²→72 plus chart offsets |0|58,752|
| 72→768 plus bias |0|56,064|
| Raw gated output768→3 |2,307|2,307|
| **Total** |**117,203**|**117,123**|

The learned-state difference is80 parameters, about.068%. Binary32 weights occupy468,812 versus468,492 bytes. Both releases retain U98,304 bytes, E2,048 bytes and32 uint64 anchor IDs256 bytes, including G's E as an auditable shared-producer artifact even though its folded forward does not need E. Total local state before registry/software is569,420 versus569,100 bytes. G's initialization intermediates are not serving state.

One chart accesses116,003 A parameter elements and116,043 G parameter elements; the only unused learned elements are other charts' embeddings/offsets. Unlike R3, this pair also has almost the same active weight count. This is not a memory-traffic or kernel-cost equality.

Leading multiply-add counts use two operations per pair:

- Common anchor projections:2*32*768=49,152 per record.
- A source controller98,304; gate122,880; output4,608; attention QKV/output65,536; two FFN affines65,536; QK/AV65,536. Total **471,552** including anchor projections.
- G controller2*(768*72+32*72)=115,200; gate110,592; output4,608; anchor projections49,152. Total **279,552**.
- A jointly requested second chart can reuse s and xW_h but must recompute chart-dependent normalization/attention:324,096 further leading operations. G can reuse s and xB+s²D:115,200 further operations.
- Add the common source router24,576 and retained overview7,084,032. New-arrival totals are **7,580,160** for A and **7,388,160** for G: attention adds about2.60% leading full-arrival arithmetic, while its local-head arithmetic is about1.69 times G. Neither ratio predicts latency.

Nonlinearities, LayerNorm, softmax exponentials/reductions, products, transfer, indexing and CPU frame processing are additional. A has2,048 attention probabilities per endpoint:8KiB, or256MiB for32,768 endpoint occurrences. One token tensor is64MiB at that population; the32-wide FFN activation is128MiB; raw inputs and each768-wide gate/value tensor are96MiB. These are individual tensors, not a peak forecast. The G72-wide controller activation is9MiB. Memory qualification includes source/graph residency, all backward saves, optimizer, transaction copies and scorer buffers.

Producing the32 anchors by farthest-first from8192 candidates has an upper bound402,653,184 leading dot-product operations plus norms/comparisons. The common Gram and sketch cost1,572,864 and32,768 leading operations. The FP32 candidate panel is24MiB and its FP64 selection work copy48MiB; no corpus-sized feature cache is implied. All producer work and its exposure belong to both arms.
