# P2 round 3 — conditional source projection, equivalences and limits

This note supports [round3-proposal.md](round3-proposal.md). Inputs are row vectors x in R768 after the release's canonical preprocessing. There are m=16 named charts. All algebra is in real arithmetic; byte persistence is a separate implementation qualification. No derivation asserts trained source-neighbor quality.

## 1. Where conditioning must enter

Let a shared source projection be p(x)=xW, W:[768,32]. A chart decoder or FiLM layer that sees only p and chart ID has the form y_j(x)=f_j(p(x)). Therefore p(x)=p(x') implies y_j(x)=y_j(x') for every fixed j. Its derivative annihilates ker(W^T). Multiplying p by a chart-dependent diagonal matrix, shifting it, or generating downstream weights from j cannot restore an omitted source direction.

The conditioner matters. If a FiLM generator itself reads full x, then its scale/offset can carry additional information. Such a model is not p-only. Also, source-dependent chart selection can convey a discrete chart ID; the nullspace assertion is conditional on the same chart/routing cell.

**Pre-projection modulation is different.** With z_j=(x*gamma_j)W, its effective source matrix is diag(gamma_j)W. The nullspaces may differ by chart. For unit x+=(1,−1)/sqrt2 and x−=−x+, the common scalar projection W=(1,1)^T gives zero for both. Post-projection modulation conditioned only on j still ties them. Pre-projection gamma=(1,0) distinguishes them. This is an information-path observation, not an attention advantage.

The [FiLM method](https://ojs.aaai.org/index.php/AAAI/article/download/11671/11530) supplies the affine-conditioning operation; the nullspace argument and example are ours. [BatchEnsemble](https://arxiv.org/pdf/2002.06715) gives the exact related identity
`W_j=W*(r_j s_j^T)=diag(r_j)W diag(s_j)`.
The Hadamard multiplier is rank one; W_j need not be rank one. This is a legitimate cheap alternative, not a failed architecture. Its input-coordinate scaling imposes a basis-dependent factorization.

## 2. Chosen model: shared24 plus chart-specific8 source channels

Learn

- S:[768,24], shared source directions;
- A:[16,768,8], chart-specific source directions;
- C:[32,32], shared mixing matrix;
- b:[16,32], chart offsets;
- H:[32,128], c:[128], O:[128,3], d:[3], shared decoder.

For requested eligible chart j:

```text
s = x S                                   # [24]
a = x A_j                                 # [8], x read before common compression
t_j = concat(s,a)                          # [32]
h_j = t_j C + b_j                          # [32]
u_j = SiLU(h_j)
v_j = SiLU(u_j H + c)                      # [128]
y_j = v_j O + d                            # [3]
```

The raw source enters the selected local projection directly. There is no earlier shared32 code through which A_j must pass. All factors train from scratch on common local source-pair events. There is no pretrained weight-adaptation assumption.

For two requested charts, s can be reused. This is per-record reuse only; neither chart's coordinate depends on the other requested charts or other records. The source router, not h_j, determines eligibility. The model does not learn a higher-dimensional router in this card.

### Exact low-rank-update and compilation forms

Let C_s be its first24 rows and C_a its final8 rows. Then

`P_j=S C_s + A_j C_a : [768,32]`,
`h_j=xP_j+b_j`.

For charts j,k,

`P_j−P_k=(A_j−A_k)C_a`, so `rank(P_j−P_k)≤8`.

Thus this is a restricted additive low-rank conditional-projection family: the chart-dependent updates share their output-side factor. It resembles the linear update/merge principle in [LoRA §4.1](https://arxiv.org/pdf/2106.09685), but all factors here train jointly from scratch and the local task is geometry, not language-model adaptation.

Conversely, a family W0+U_j V with full-row-rank V:[8,32] can choose an invertible C whose last8 rows equal V. Decompose W0 C^{-1}=[S,A0] and let A_j=A0+U_j. The chosen form reproduces that family. Singular C can reduce capacity and is not assumed invertible after training.

For finite frozen chart IDs, all P_j can be computed offline. There is no need to execute a hypernetwork at inference. A generator taking only a frozen chart embedding is an alternative training parameterization of fixed chart weights. This does not make optimization equivalent, nor make the generated weight table free to store.

### What a shared hypernetwork factor still loses

If A_j=U R_j with one U:[768,r0] shared across charts, all outputs factor through [xS,xU], a common code of width at most24+r0. Varying R_j or adding a chart-dependent nonlinearity after that code cannot recover its nullspace. A low-dimensional chart embedding is not itself an input bottleneck; the restriction depends on how it generates **source-side** factors.

An unrestricted linear generator for vec(A_j), conditioned on sixteen independent chart codes, has no automatic advantage over a sixteen-entry A table. Reducing the generator's basis can save state but constrains the family. Complexity in the weight generator is not new source information.

## 3. Information retained and information still discarded

Let B=[S,A_1,...,A_16]:[768,152]. Every preactivation h_j, and hence every registered output, is a function of xB. Therefore

`rank(B)≤min(768,24+16*8)=152`.

For any two charts, their preactivation bank depends on at most24+2*8=40 linear source coordinates. Each individual chart depends on at most32. The model has a global shared linear bottleneck of at most152, rather than an obligatory early32 bottleneck. It is **not an injective source bank** like R2's retained T0.

The registered sixteen-output derivative is at most48 simply because there are sixteen3D outputs. At a fixed pair of eligible charts it is at most6. Neither the152 preactivation bound nor the old rank48 witness proves that a32D sufficient code for the deployed top-two interface is impossible. The reason to test the model is useful conditional specialization under finite training/cost, not an ambient-dimensional impossibility claim.

**A fixed-model collision remains possible even without a routing change.** Since rank(B)≤152, ker(B^T) has dimension at least616. Add orthogonality to the fifteen centroid differences and to a unit base point x0: at least600 dimensions remain in ambient768. Choose nonzero v in that intersection. The unit inputs

`x±=(x0±t v)/sqrt(1+t²||v||²)`

have identical xB and hence identical coordinates in every registered chart. Their centroid-distance comparisons are identical between x+ and x−; sufficiently small t preserves a strict original membership margin. The source inputs are distinct. This is a construction on ambient inputs, not evidence that the actual source manifold visits such directions.

A full-value gate can distinguish this particular v by setting its gate to one and choosing one output weight along v. The conditional projection could also relearn a direction along v. This example exposes a frozen model's limitation; it is not a universal separation of the trainable families or a prediction that the gate wins on the corpus.

### A local unit-sphere function the gate can represent and P cannot

There is also a stronger, deliberately synthetic **function-class** limitation for a single fixed chart. Use a neighborhood of x0=e768 on the unit sphere, with tangent coordinates z in R767 and x(z)=[z,sqrt(1−||z||²)]. Choose source centroids with strict nearest-two margins there, so the chart ID stays fixed on a sufficiently small neighborhood.

The first scalar output of any P head is f(xP_j+b_j) for a smooth f:R32→R. At z=0 its Hessian has the form

`H_P = P_t H_f P_t^T − alpha I_767`,

where P_t contains the first767 rows of P_j and alpha is the inner product of the decoder gradient with its final row. Consequently `rank(H_P + alpha I)≤32`. The sphere's curvature contributes an isotropic term; ignoring that term would make an ambient Hessian argument invalid after normalization.

The declared G head can realize, using only17 of its77 controller units,

`y_1(x)=sum_{r=1}^{17} x_(2r) [1+SiLU(x_(2r−1))]`, with y_2=y_3=0.

Set the controller columns to odd coordinate axes, gate matrix entries V[r,2r]=1, output weights W[2r,1]=1, and all remaining used offsets/weights to zero. In the sphere coordinates above, the Hessian at z=0 has seventeen blocks `[[0,1/2],[1/2,0]]` and733 zero eigenvalues, because SiLU'(0)=1/2. Its eigenvalues are +1/2 (multiplicity17), −1/2 (17), and0 (733). For every scalar c, `rank(H_G−cI)≥34>32`; the minimum occurs at c=0. Thus no P head can equal this G function on that neighborhood, regardless of how P relearns its projection.

This proves a limited expressivity obstruction for a **linear source projection followed by a smooth decoder**. An unrestricted nonlinear32D code could encode this scalar function directly; this is not a universal32D information lower bound, nor evidence that this manufactured output has good source-neighbor geometry. It supports keeping the full-value gate as a serious control. The bounded CPU check verifies the analogous ambient7/tangent6/code3 construction, whose minimum shifted-Hessian rank is4.

### Basis changes and identifiability

For an orthogonal source change x'=xR, take S'=R^T S and A'_j=R^T A_j. Every h_j and y_j is unchanged. Thus the chosen **function class** has a simple basis-change correspondence. This avoids treating particular source axes as semantic features. It does not prove identical training: Xavier-uniform initialization and Adam's elementwise moments are not generally rotation-equivariant.

Source-factor coordinates are not identifiable. For invertible block-diagonal T=diag(T_s,T_a), replacing S by S T_s, every A_j by A_j T_a, and C by T^{-1}C leaves every h_j unchanged. Consequently raw factor norms or individual channel labels are not intrinsic evidence of useful geometry. Inspect effective P_j subspaces, output ranks/neighborhoods and actual coordinates, not just a visually interesting factor heatmap.

## 4. Full-information gated control

The mandatory comparator receives the same canonical x and requested j, with a complete raw-value path:

```text
r_j = SiLU(x G + beta_j)                   # G:[768,77], beta:[16,77]
g_j = 1 + r_j V + eta                      # V:[77,768], eta:[768]
y_j = (x * g_j) W + delta                  # W:[768,3], delta:[3]
```

There is no preceding shared32/22 source projection. Although the controller has77 hidden units, all768 raw values reach the final chart-conditioned multiplication. It is a stronger source-access control than the discarded R2 shared22 MLP. Both models can use chart identity; the comparison does not isolate conditioning versus no conditioning.

Its differential is

`dy = dx diag(g_j) W + dx G diag(SiLU'(xG+beta_j)) V diag(x) W`.

The first term is the full raw-value path; the second changes input-dependent gates. The controller is not the sole value bottleneck. Its multiplicative factorization and basis dependence differ from the conditional projection's linear subspaces. P has98,816 chart-specific source-factor/bias parameters versus G's1,232 chart offsets; G performs much more shared work per requested chart. Equal resident parameters therefore do not equate capacity allocation, function classes, optimization, active capacity or FLOPs. This is a concrete allocation/specialization comparison, not an isolated effect of adding chart identity.

A conventional full-input chart MLP is also concrete: [x,e_j]:784→155→3 with SiLU, sixteen learned16D embeddings, **122,399 parameters**. Its shared155-dimensional first projection is wider than the chosen projection's entire152-dimensional source bank; the earlier shared22 objection does not transfer mechanically. It still has different depth/conditioning structure. This is an unfunded alternative, not a third mandatory fit or a theorem that the gated control dominates it.

## 5. Gradients and optimization

Let g_h=∂L/∂h_j for one endpoint. Define q=g_h C^T and split it as q_s:[24], q_a:[8]. Then

`∂L/∂S=x^T q_s`,
`∂L/∂A_j=x^T q_a`,
`∂L/∂C=t_j^T g_h`,
`∂L/∂b_j=g_h`.

All other A_k receive zero data gradient for that endpoint. For an edge both endpoints use the same requested chart and their gradients add. S/C/decoder receive all charts' gradients, so cross-chart interference can help or hurt. The hard frozen router is not differentiated; no soft-routing surrogate is silently optimized.

For un-clamped q=1/(1+s), s=||y_a−y_b||² and binary label z,

`dBCE/ds = z/(1+s) − (1−z)/(s(1+s))`,
`dBCE/dy_a = 2(y_a−y_b) dBCE/ds`,
`dBCE/dy_b = −dBCE/dy_a`.

Outside the active interval of the declared clamp, its derivative is zero. Completely collapsed coordinates can therefore be an optimization trap; neither head initializes its final output to zero. The common clip/optimizer does not itself enforce a useful map or a well-conditioned P_j.

Both models optimize only the same displayed3D pair loss. No unilateral32D auxiliary geometry loss is added to the projection. Its code ranks can be diagnostic, but a latent score cannot replace default-view source-neighbor recovery. The experiment is a local geometry/cost comparison, not a claim that the shared24 features become a useful overview router.

## 6. State and arithmetic

An i→o affine has io+o parameters. Shared matrices without biases are stated explicitly.

| Part | Projection P parameters |
|---|---:|
| S768×24 |18,432|
| Sixteen A_j768×8 |98,304|
| C32×32 |1,024|
| Sixteen b_j32 |512|
| Shared32→128→3 decoder |4,611|
| **Total** |**122,883**|

One requested chart accesses18,432+6,144+1,024+32+4,611=**30,243** parameter elements, while all122,883 remain resident. This is an active-weight count, not a cache/memory-traffic measurement. FP32 learned weights occupy**491,532 bytes**.

The gate has768×77=59,136 input weights;16×77=1,232 chart offsets;77×768+768=59,904 gate-output parameters;768×3+3=2,307 output parameters. Total **122,579**, only304 fewer (about0.247%). Weights occupy**490,316 bytes**; one chart accesses121,424 parameter elements.

Leading multiply-adds count as two operations:

- Projection first chart:2*(768*24+768*8+32*32+32*128+128*3)=**60,160**.
- Projection second chart sharing xS: **23,296**.
- Gate first chart:2*(768*77+77*768+768*3)=**241,152**, plus768 elementwise gate products.
- Gate second chart sharing xG: **122,880**, plus768 products.
- Frozen source routing16×768 dot products: **24,576**, plus input/centroid norm, comparisons and tie handling.
- Dense compiled P export:16×768×32+16×32+4,611=**398,339 parameter-equivalent coefficients /1,593,356 bytes**; one chart **58,112** leading FLOPs. It saves the32×32 mixing operation but loses the cheap shared24 path when two compiled charts are evaluated independently.

Norms, biases, SiLU, additions, memory traffic, gathers and kernel launch overhead are excluded from these leading counts. Sparse chart gathers can lose to a larger dense GEMM on real hardware. There is no claimed latency from these formulas.

The retained overview's metadata reports3,546,371 parameters and14,185,484 FP32 weight bytes. Its stated residual-bottleneck configuration has**7,084,032** leading forward FLOPs. Adding one route/default chart yields **7,168,768** for P and **7,349,760** for G, before excluded operations. Thus the new-arrival arithmetic difference is only about2.46%, despite the much larger local-head difference. A local detail-placement speedup must not be described as a whole-atlas speedup.

For a canonical input already requested for local placement, route+one-chart leading work is84,736 versus265,728. Both paths still pay source-input access, canonical preprocessing if starting raw, eligibility, frame transforms and reference decoding/loading. The primary timing contract distinguishes this local operation from first-arrival root+route+local.

Training32,768 endpoint occurrences alone need96MiB of FP32 canonical inputs. P's128-wide decoder activation is16MiB; G's768-wide gate or gated-value tensor is96MiB each. These are single tensors, not peak memory forecasts. No corpus-wide hidden activation cache is required. A full reference-coordinate cache for root plus two chart coordinates/two uint8 chart IDs/one uint64 stable ID is46bytes per record before indexes/containers; retaining only a default chart changes the capability and is not silently assumed.

## 7. Attention, generated weights and the main claim

Fixed chart queries attending to source-feature tokens can be useful but are normalized scalar gates once the query parameters freeze. Source-dependent queries/keys add input-dependent interactions, as R2 studies. Neither is required for the chosen conditional projection. A finite chart-specific linear projection is exactly a static conditional MLP input layer at release time.

CondConv's linear-operator mixture can be evaluated before a common activation; mixing outputs after different nonlinear chart decoders is generally another function and can collapse coordinates. Its convolutional spatial-reuse efficiency argument does not automatically apply to one768D vector.

The surviving question is therefore practical: **under equal source information, chart events and approximately equal resident local capacity, does chart-specific linear compression yield useful default-view geometry at a better measured local-placement cost than a full-value nonlinear gate?** A win supports that concrete specialization/sharing recipe. It does not isolate attention, prove a32D information lower bound, establish learned routing, or show that all conditional projections outperform ordinary MLPs.

