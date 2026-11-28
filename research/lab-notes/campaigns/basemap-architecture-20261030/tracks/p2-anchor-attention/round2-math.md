# P2 round 2 — information-preserving views, interactions and chart access

All formulas use real arithmetic unless stated otherwise. Row-vector inputs have dimension D=768. This note supports [round2-proposal.md](round2-proposal.md); it proves properties of the specified computation, not source-neighbor quality.

## 1. An injective bank before attention

Let `A:[768,256]` be learned, `E:[16,64]` be learned slot offsets, and `Q:[1024,1024]` be a fixed orthogonal signed/permuted normalized Walsh–Hadamard transform. Define

`t(x) = [x, xA] Q + vec(E)`, `T0(x)=reshape(t(x),16,64)`.

Q uses one fixed input sign vector, normalized Hadamard, and one fixed output permutation. All seeds and arrays are release state. No input-dependent normalization or activation occurs before this retained bank. A initializes to zero, so initial pair distances are exactly source Euclidean distances in real arithmetic. The learned extra 256 features are redundant linear views, not independent source dimensions.

For `delta=x−x'`, orthogonality gives

`||t(x)−t(x')||² = ||delta||² + ||delta A||²`.

Hence the bank is injective for **every** A, and its inverse on its image is

`x = first768((t−vec(E)) Q^T)`.

Writing the column-convention input Jacobian as `J_T = Q^T [I; A^T]`,

`J_T^T J_T = I + A A^T`, so `sigma_min(J_T) ≥ 1`, `rank(J_T)=768`.

This removes the first-round architecture's compulsory `rank≤32` information restriction before its attention. It does not make learned distances equal source distances after A changes: different directions can expand by different factors. It does not guarantee injectivity of any subsequent nonlinear mixer, head or 3D output. In FP32, cancellation, overflow or rounding can still merge distinguishable inputs; the real-arithmetic lower bound is not a byte-level certificate. Large `||A||` increases the condition number and absolute reconstruction error. Record its norm and bank round-trip error on exposed qualification inputs.

Four residual mixer blocks produce `Z:[16,64]`. The overview still uses `p=affine1024→32(vec(Z))` and `y=MLP32→128→3(p)`. Unlike round 1, **T0 is also retained for chart readout**, even if processing Z discards a direction. Storing T0 in normalized form would break this guarantee; keys may be normalized, but the proposed chart values read the raw bank.

## 2. Dynamic attention versus multiplicative gating

For one self-attention head, with input-dependent `q_i,k_j,v_j`,

`a_ij=softmax_j(q_i k_j^T/sqrt(32))`, `o_i=sum_j a_ij v_j`.

Its differential is

`d o_i = sum_j a_ij d v_j + sum_j a_ij(v_j−o_i) d ell_ij`,

`d ell_ij = ((d q_i) k_j^T + q_i (d k_j)^T)/sqrt(32)`.

The first term transports value changes; the second changes their pair-specific weighting. Every source-view query and key varies with x. There is no fixed initial query to fold into a single scalar token gate. This does **not** separate attention from a sufficiently capable joint function of the same bank.

Without normalization, an affine view `t_i=xB_i+e_i` gives a logit with quadratic part `x B_i W_Q W_K^T B_j^T x^T/sqrt(32)`, plus affine/constant terms. The head is then exactly a softmax-gated mixture of affine view values with quadratic logits. With LayerNorm it remains a pointwise gated mixture, but those logits are no longer quadratic polynomials. This is another useful simpler description: the proposed interaction is among constructed features of one x, not a query-time discovery of corpus relationships. Multiplicative MLP gates can also construct cross-view products.

The strongest mandatory control is a gMLP-style residual block. For `X:[16,64]`,

```text
[U,V] = split(SiLU(affine64→336(LN64(X))))    # each [16,168]
Vn = LN168(V)
G = U * (S Vn + b[:,None])                   # S:[16,16], b:[16]
Xnext = X + affine168→64(G).
```

S and b are static parameters, but the operation is not devoid of dynamic interactions. Before the output affine,

`dG_i = diag((S Vn+b)_i) dU_i + diag(U_i) sum_j S_ij dVn_j`.

Its input-dependent gates modulate cross-view responses. The scientific contrast is **normalized pair-specific attention versus this multiplicative shared mixer**, not “dynamic” versus “no interactions.” The adaptation uses SiLU and width 168 for matching; it is not the exact published gMLP hyperparameter recipe. Initial S is near zero and b is one, following the source's stability rationale. See the [claim-level source record](round2-sources.md).

Both attention and gating have four blocks, the entire `[16,64]` residual interface, identical initial A/E, identical code/root heads, losses, support and committed events. Shared module initial values are copied; end-to-end learned features may diverge. This estimates the mixer intervention including its upstream adaptation. It does not hold final learned bank features identical, since A and E can adapt differently.

A further concrete full-information alternative is `Xnext=X+reshape(affine16→1024(SiLU(affine1024→16(flatten(LN64(X))))))`. The full X remains in the residual. It is much cheaper, but has a different low-rank nonlinear update structure. It is a defined frontier alternative, not an additional mandatory fit.

## 3. Chart queries can use directions absent from p

For chart j, let `e_j:[16]`, query `q=affine48→64([p,e_j])`, and learned offsets `L:[16,128]`. Define

`B_delta = delta*[T0,Z] + repeat_rows(tile4(p)) + L`,

where `delta=1` is full access and `delta=0` is the bottleneck control. The head performs two-head cross-attention with queries from `LN64(q)`, keys from `LN128(B_delta)`, **values from unnormalized B_delta**, an output projection, query residual, pre-LN FFN64→128→64, and final affine64→3. All fitted heads use the same rule and parameters/shapes; only delta changes in the access comparison.

The full input tuple `(p,B_1)` recovers T0 by subtracting the known p term and offsets, hence retains x. The head can still throw information away. Normalizing only keys avoids the deterministic loss of per-token additive shifts that would occur if LayerNorm also replaced the raw value input. It does not prevent a learned value projection or softmax from collapsing useful distinctions.

For a fixed chart, the full head's input derivative can contain

`J_y,x = J_y,q Q_p J_p,x + J_y,B0 J_T,x + J_y,BZ J_Z,x + J_y,Bp J_p,x`.

Thus a direction `v in ker(J_p,x)` can still affect y through the T0/Z terms. The bottleneck head is `h_j(p(x))`, so its derivative annihilates every such v. This is a representational opportunity, not an empirical claim that fitted p loses relevant directions or the full head learns to use them.

**Constructive separation from a shared narrow code.** Let 16 tokens carry three independent coordinates each. A chart-specific fixed query gives its matching token logit kappa>0 and the other 15 logits zero. The chart mixing matrix is

`M = ((exp(kappa)−1) I + 11^T)/(exp(kappa)+15)`.

Its eigenvalues are one and `(exp(kappa)−1)/(exp(kappa)+15)>0`, so `rank(M kron I3)=48`. Sixteen named 3D outputs can jointly preserve 48 independent directions, while all outputs passing through one differentiable 32D code have joint Jacobian rank at most 32. This is a mathematical comparison over all registered outputs, **not 48 dimensions shown to a user at once**. Production membership permits only two eligible charts, and the specific source-neighbor relevance still requires measurement.

The construction uses fixed chart gates and could be implemented by a linear conditional readout. It therefore proves an **information-access** distinction, not an attention advantage. It is an interface-level witness, not a claim that the specified normalized learned head attains rank48 or that a fitted model does so. A full-input conditional MLP can also exploit a direction outside p.

For the conditional decoder test, the strongest fitted MLP receives the *same computed features*: `[vec(T0),vec(Z),p,e_j]:[2096]`, affine2096→22, SiLU, affine22→3. Its 46,459 parameters include the chart embeddings, versus 47,555 in the full/bottleneck attention head. It has no compulsory shared p-only bottleneck before the chart is supplied. Its hidden width is smaller and its arithmetic lower; conclusions are restricted to this comparator, not all conditional MLPs.

An additional specified, **unfunded** gated-head alternative uses `r=SiLU(affine48→19([p,e_j]))`, `g=1+affine19→2048(r)`, then `y=affine2048→3(g*vec([T0,Z]))+affine32→3(p)`. It has 48,393 parameters and92,128 matrix FLOPs plus2,048 gate products. Its complete value path avoids a narrow hidden projection, but its gate only sees p and chart ID; the joint MLP can apply nonlinearities to the entire bank. Neither comparator is asserted uniformly stronger. This alternative prevents treating a selected MLP's hidden width as a theorem that attention is necessary, without adding a fourth head to the card.

## 4. Tokenization and basis caveats

Embedding axes are not words, pixels or scientifically named table columns. Direct scalar-axis tokenization is legal but has no automatic semantic justification. Our fixed orthogonal mixing distributes all inputs across dense views, and the learned xA branch provides adaptable global linear features. This avoids claiming that a contiguous group of 48 input coordinates is one semantic entity. The chosen tensorization is nevertheless a structural prior.

Orthogonality of Q preserves information; it does **not** make the token-sharing architecture invariant to arbitrary source rotations. A change of source basis must be accompanied by appropriate changes to preprocessing/parameters to preserve a model. Keeping the same restricted token operations under a different Q can change its inductive bias. Signed Hadamard mixing is not a Haar-random rotation, and the single-seed screen does not establish orientation robustness.

A simple failure witness is `f(x)=x_1^4+x_2^4`. Use unit query `(0,0,1)` and unit references `(1,0,0)` and `(0.8,0.5,sqrt(0.11))`. Their source squared distances are2 and approximately1.336675, so the latter is closer under Euclidean and cosine distance. f also initially places the latter closer:1 versus0.4721 from query coordinate zero. Rotating the first two axes45degrees preserves all source distances and norms but changes f to0.5 versus0.71605, reversing that display ordering. This refutes a universal basis-invariance claim for a fixed coordinatewise rule. It does not prove a trained token architecture cannot compensate.

Conversely, an unrestricted learned first affine W can absorb `x→xO` by `W→O^T W`; its function class has a simple basis-change correspondence. Even that does not establish identical Adam training: elementwise second moments are not covariant under dense orthogonal rotations. No training invariance is claimed here.

## 5. Other constructive failures

- **Information retained, output collapsed.** Two values a and −a with uniform attention average to zero for every a. Residuals and raw-bank access make a better solution possible; they do not force it.
- **Wrong anisotropy.** `A` can strongly amplify a source direction unrelated to useful local neighborhoods. The exact noncontraction identity then holds while source ranks worsen.
- **Normalization erasure.** `LN(v+c*1)=LN(v)` even with positive epsilon. If all chart value information passed through LN, a p-null direction producing these shifts could disappear exactly. Raw values remove this particular forced loss, not every head nullspace.
- **No information separation on low intrinsic dimension.** If relevant source data lie on a manifold that p embeds injectively, the p-only head may be sufficient. Full-bank gains cannot be assumed from ambient dimension 768.
- **Routing exclusion.** For fixed memberships, `R_B≤C` and `1−R_B=(1−C)+(C−R_B)` still bind. Full feature access cannot recover a source neighbor excluded from the served view.
- **Batch attention violation.** Feature-token attention is per record. Attending across incoming records would change old coordinates after additions, even if input order merely permutes outputs.

## 6. Count derivations

An affine i→o has `io+o` parameters. A has no bias: 768×256=196,608; E adds 1,024. Four SABs contribute 4×33,472. Final code projection adds 32,800; root decoder adds 4,611. Total **368,931**.

One gated block has: 64→336 affine 21,840; 168→64 affine 10,816; width64/168 norms 128+336; spatial matrix/bias 272. Total **33,392**, only 80 fewer than SAB. Four-block gated root: **368,611**. The joint MLP block has 33,936 and its root **370,787**.

For n=16,c=64,f=128, SAB leading FLOPs are `8nc² + 4n²c + 4ncf = 1,114,112`. Gating has `2n*64*336 + 2*168*n² + 2n*168*64 = 1,118,208`, before 2,688 elementwise gate multiplications and nonlinearities. The joint MLP block uses 65,536 leading FLOPs.

Common root work is `2*768*256 + 2*1024*32 + 2*32*128 + 2*128*3 = 467,712`. The implicit transform adds 10,240 Hadamard additions, 1,024 normalizing multiplies and at most 1,024 sign operations, plus permutation traffic. Structured totals: A **4,936,448**, G **4,952,832**, J **742,144** under this arithmetic convention. Normalizations, activations, softmax and gating products are separately excluded and must be timed.

At export, the linear view map can instead fold into W=`[I,A]Q:[768,1024]`. It uses 1,572,864 matrix FLOPs instead of 393,216 plus the 12,288 transform operations, and 3,145,728 coefficient bytes instead of 786,432 plus compact transform metadata. This increases derived work but may improve actual kernels; it is a separately qualified export, not an asserted speedup or byte-equivalent reassociation. The dynamic attention itself cannot be folded into constant weights.

The chart cross-block has 41,920 parameters: Q/O maps 8,320, K/V maps 16,512, FFN 16,576, norms 512. Embeddings 256, query affine 3,136, output 195 and L offsets 2,048 give **47,555**. Its leading first-chart work is **584,064**; a second requested chart sharing dynamic K,V adds **59,776**. The MLP head has `2096*22+22+22*3+3+256=46,459` parameters and **92,356** matrix FLOPs.

One raw bank is 4,096 bytes/record, and `[T0,Z]` is 8,192 bytes. Caching it for one million records would add **8.192 GB**, before metadata, so the card does not retain these corpus-wide activations. A full 32,768-endpoint update materializes 128 MiB for T0 alone; one gated block's `[16,336]` expansion alone is 672 MiB. Actual saved activations, optimizer state, buffers and microbatching determine peak memory, not either of these single-tensor counts.
