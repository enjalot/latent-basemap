# M1 round 3: an exactly integrable coordinate map for routing and named views

**Research proposal, not an admitted run.** The proposed map learns a bounded invertible deformation of a common 32D producer code. Its metric, routing distances and chart features all come from the same explicit coordinates. This eliminates the arbitrary-path and finite-quadrature ambiguity in round 2. It also has a decisive limitation: a square Euclidean pullback is intrinsically flat, and its exact implementation is ordinary coordinate learning.

The useful question is therefore narrow: **does a globally conditioned invertible parameterization improve routing or common-window 3D recovery over an otherwise matched unconstrained residual coordinate network, enough to justify its training constraints and precision cost?** An unchanged-producer control checks whether either new operator is needed. A gain would support the bounded parameterization as a learning prior; it would not demonstrate learned curvature, a new geodesic algorithm or guaranteed 3D fidelity.

The single complete screen costs a forecast **1.80 GPU-stage hours standalone, or 1.35 incremental hours only with exact, already-funded producer reuse**. It can replace the M1 round-two 2.00 h breadth card or compete as a smaller alternative inside the existing M1 allocation. It adds no tranche to the 48-hour program and reserves no automatic follow-up. Native arithmetic and whole-roster cost admission remain open.

## 1. Why test this connection

The frozen [round-two revision](round2-revised.md) constructs an integrable field in the actual prescribed network whose exact coordinate integral is increasing, while its three-node feature folds. Exact integrability of a tensor field alone was insufficient to validate a finite numerical feature. Here the endpoint coordinates themselves are primary; no integration is performed.

The frozen M2 [flow revision](../m2-transport-flow/round1-revised.md) and [math](../m2-transport-flow/math.md) make a second distinction: hidden invertibility survives neither arbitrary final projection nor arbitrary neighbor reordering. Its residual-head control and complete producer accounting carry over. We choose two globally contractive residual branches rather than clipped affine coupling because a bound on diagonal coupling scale alone leaves conditioner shear uncontrolled. This is a different mechanism and information contract from M2's two retained 4M encoders.

The [04:06 update](../../evidence/context-update-0406.md) supports native 3D as the display baseline and leaves fine-neighbor losses unresolved. No global root gain is required to recognize a useful local chart. No hidden-distance or routing gain is counted as a displayed 3D result.

## 2. Producer, exact forward map and its comparator

Canonical input is the campaign's normalized 768D representation, with its frozen preprocessing: MONET's existing PCA-transformed DINO representation for this screen. Existing preprocessing support and upstream embedding provenance remain inherited information. The common producer is the **exact E32-scale arm from [round1-revised.md](round1-revised.md)**: small width 1024/neck 768 residual body, 1024→32 head split e16/a16, \(v=4\tanh(\|a\|/4)a/\|a\|\), \(\beta=.25+3.75\operatorname{sigmoid}(\eta)\), root 32→128 SiLU→3 on [e,v], and Euclidean hidden code u=[e,βv]. It has 3,580,708 learned scalars including the root and β.

The producer is frozen before the new stage. Use u directly in its existing FP64 metric path. There is **no new round-two radial cap**. “Unchanged” refers to this existing learned code; the producer's own v cap and β are retained. No downstream operator can recover distinctions already lost by the 768→32 producer.

The candidate has two blocks, l=1,2:

\[
h_0=u,\quad h_l=h_{l-1}+.25\widehat V_l\tanh(\widehat W_lh_{l-1}+b_l),\qquad\phi(u)=h_2.
\]

W_l is 128×32, V_l is 32×128, b_l is 128. There is no output bias. Each raw matrix M is divided by

\[
\rho(M)=(1+2^{-12})\sqrt{\max(1,\max_i\sum_j|H_{ij}|)},
\]

where H=MᵀM for W and H=MMᵀ for V. This differentiable-almost-everywhere normalization bounds the spectral norm by 1 in real arithmetic. It uses four 32×32 Grams per update, computed once and shared by all endpoints. Freeze the effective matrices at release; normalization is absent from serving. Exact subgradient and numerical qualifications appear below and in [round3-math.md](round3-math.md).

The map has 16,640 learned scalars and 32,768 dense multiply/add FLOPs per point, plus 256 tanhs. Its real-arithmetic singular values lie in [.5625,1.5625], its metric eigenvalues in [.31640625,2.44140625], and its total displacement from u is at most 5.656854 code units. This is a bounded deformation, not a globally bounded coordinate image.

The **free-coordinate comparator f** uses exactly the same two residual blocks, dimensions, tanh, .25 multiplier and 16,640 learned scalars, but no normalization. It has the same endpoint/serving arithmetic and may become noninjective. It is more expressive and lacks a global conditioning guarantee. The contrast includes the normalization's regularization and optimization effects; it cannot isolate topology from those effects.

For both networks use FP64 parameters, gradients and Adam state in this small operator stage; raw candidate W entries are seed 42 normal with standard deviation 1/√128, b=0 and V=0. Initialize the free W with an exact FP64 copy of candidate effective W, and its b,V identically. Both functions and hidden branch activations agree initially. Initially W/b task gradients vanish because V=0; V gradients can be nonzero. Candidate raw-W decay versus free effective-W decay is a known optimization difference, retained as part of the recipe. There is no post-outcome tuning of constraint, scale, depth or initialization.

The **identity control U** uses φ_U(u)=u and pays no operator fit. It has both a native router and a fresh common-window chart head. Comparing only against a newly trained operator could otherwise credit recovery of self-inflicted damage or fresh chart training to invertibility.

## 3. Metric, chart feature and exact ordinary-coordinate equivalence

For the candidate define G(u)=Jφ(u)ᵀJφ(u). The map is a global diffeomorphism R32→R32, so the ambient intrinsic distance is exactly

\[
d_G(u,p)=\|\phi(u)-\phi(p)\|.
\]

The local feature ψ_j(u)=φ(u)−φ(p_j) is the intrinsic logarithm expressed in the orthonormal frame Jφ(p_j)⁻¹. The same feature is simply the difference of ordinary Euclidean coordinates. A same-code “Euclidean replacement” therefore produces the **identical program**: no separate fit is justified. Native unit checks must compare its outputs and gradients exactly under the same arithmetic path.

The pullback is intrinsically flat. Its metric can vary and be anisotropic, but it cannot express arbitrary curved geometry. It defines ambient distances, allowing paths anywhere in R32; it does not compute paths constrained to a source manifold or the producer's reachable image. The latter may have holes, dimension loss or nonconvexity. No data-manifold assumption repairs that distinction.

For each of the three feature arms Φ∈{φ,f,I}, fit a shared chart head

\[
y_j(x)=T_j H_\omega(\Phi(u(x))-\Phi(u(p_j)),\tau_j),
\]

with H:(32+8)→128 SiLU→3 and sixteen 8D tokens. Initialize each head weight matrix from independent normal entries with standard deviation 1/√fan-in, biases zero, using a single seed 43 tensor set copied across arms. Initialize tokens with seed 44 independent normal entries of standard deviation .02, likewise copied. Freeze initial tensor hashes in the execution manifest. The head and tokens have 5,763 resident learned scalars, of which 5,643 are active for one selected chart, and 11,008 dense FLOPs. T_j is a frozen 3D similarity frame with 13 stored scalars. Coordinates are emitted in FP32, and primary scoring uses those actual emitted coordinates.

The final 32→3 map can collapse distinctions even when φ is identity. Hidden chart centering does not add information: different ψ centers differ by constant translations. Token-conditioned heads can nevertheless learn different useful 3D allocations. The experiment tests these final outputs, not a claim that hidden metric preservation survives decoding.

## 4. Fixed views and insertion contract

Select sixteen prototype **training IDs once**, using source-space farthest-first on the first 32,768 training IDs in the frozen hash order, with stable-ID ties and first-ID initialization. The source metric and panel are inherited from the existing graph/data contract; the panel supplies additional calibration use of training information, not new rows. Encode these fixed records through u and each learned operator. They are not population centroids and do not move on insertion.

The initial three chart heads use **common U windows**, top-one nearest prototype under \(\|u-u(p_j)\|^2\). Freeze their memberships before operator fitting. Thus every head has exactly the same training eligibility, local events and evaluation coverage C. A change in C across their display scores is an implementation error.

Separately score native routers for U, φ and f, using squared distance in their respective 32D coordinates and the same prototype IDs. Tie-break by stable prototype ID. These three routing readouts evaluate coverage and root-filtered recovery on the unchanged common root. **Native φ-window heads are not fitted by this card.** A useful native router and a useful common-U head are distinct findings; their combination is untested until a prospective substitution funds native-window heads.

The release API is:

    root(x, release) -> common producer's canonical 3D root
    memberships(x, release) -> [nearest U prototype ID], margins, flags
    place(x, chart_ID, release) -> emitted chart coordinate if U-eligible
    window_registry(release, population_revision) -> IDs, frames, counts, root markers
    switch(record, root, eligible_chart, release) -> discrete canonical endpoint
    select_region(rectangle, release) -> unsupported

Root is contract F; chart placement is contract A under the [navigation contract](../../navigation-contract.md). Top-one overlap is empty; sibling seam error is N/A. A supplied chart ID does not bypass eligibility. No candidate union, top-two placement, learned viewport selection or continuous zoom is hidden in this card. Reference insertion appends frozen coordinates/membership and updates population counts; it cannot refit prototypes, frames, network or existing coordinates. The registry identifies its population revision, since occupancy changes independently of model release.

Frame fitting uses at most 4,096 training members per chart, fixed hash order. Fit the training-only similarity to the common root. Fewer than 256 members is flagged. Rank below two or nonpositive fitted scale uses identity rotation/scale and translation to the root prototype marker, with a flag. No query rows determine the frame. Positive similarities preserve ranks in real arithmetic, but FP32 emission may introduce ties; pre/post-frame rank and collision audits remain compulsory.

A cold common-window placement costs one producer, sixteen cheap U distances, one selected operator evaluation and one head. No Jacobian, inverse or geodesic is evaluated. A native φ router similarly needs only one φ evaluation and cached φ prototypes, unlike round 2's48 field-network calls. At K16, balanced payload would still be 62,500 records at 1M and 6.25M at 100M; this screen establishes neither fine-resolution navigation nor 100M serving utility.

## 5. Exact training and information ledger

Initial support is existing MONET A1M with its existing weighted source graph. Evaluation uses the existing clean 1M reference cohort and established development query/family roles. Keep fitted and unseen roles separate. Protected outcomes stay closed. No new graph is constructed. Exact source-top 15 truth is reusable only if IDs, reference population, metric, precision and source/map tie rules match; otherwise price its construction before admission or defer the card.

A reused producer must have the exact round-one E32-scale support, preprocessing, graph, event keys, horizon, losses, architecture, arithmetic and checkpoint manifest. “An available 32D model” is insufficient. Standalone cost includes one fresh producer:161,551 successful updates, batch 16,384, AdamW(.9,.999), ε=10⁻⁸, decay .01, cosine LR starting .001 on fixed horizon 323,102, no warmup/floor. Loss is mean root BCE plus mean hidden E32 BCE plus differentiable occurrence-mean moment penalty .001[(mean‖e‖²−4)²+(mean‖v‖²−4)²]. The [frozen recipe](round1-revised.md) and [signed-softplus clarification](round1-clarification.md) govern its complete computation. No M2 parent checkpoint is reused.

All global accepted batches have 1,638 positives and 14,746 negatives. Positive ordered source edges are drawn with probability proportional to their inherited graph weight, target 1 and accepted-event loss weight 1. Negatives are uniform ordered distinct support pairs, target 0 and weight 1; a known positive drawn as a negative stays negative. Weights enter sampling once, never again in loss reduction.

Both learned operators receive the same 32,768 successful-update event stream:53,673,984 positive and 483,196,928 negative events each. Freeze u; no producer gradient flows. Use AdamW(.9,.999), ε=10⁻⁸, decay .01, constant LR .001. For score s=‖Φ(u)−Φ(v)‖² and label y use

\[
L={1\over B}\sum_b\operatorname{softplus}((2y_b-1)t_b)+.001(M-M_0)^2,
\quad t_b=\log1.9328+.7905\log(s_b+10^{-8}),
\]

where M=mean s is differentiable and M₀=mean‖u−v‖² on the same batch is detached. The penalty anchors pair scale in the unchanged producer's squared-distance units; coefficient .001 carries inverse fourth-power units for dimensionless loss. It does not constrain f's derivatives or guarantee ranking preservation. No density/logdet target, inverse reconstruction loss, curvature penalty or optional rescue regularizer is introduced.

Freeze operators, then train **three** common-U heads,16,384 updates each, same architecture, initialization, tokens and local events. Local positive edges are exactly the existing graph edges whose endpoints share a U chart. Draw charts proportional to retained positive weight and edges proportional to their weight; accepted targets/weights are 1/1. For negatives draw chart j proportional to n_j(n_j−1), then a uniform ordered nonself pair in that chart, target/weight 0/1. Disjoint top-one windows need no rejection or inverse-multiplicity weight. Every accepted batch retains the 1,638/14,746 split. Each head sees 26,836,992 positive and 241,598,464 negative events. Optimize mean signed-softplus BCE on pre-frame 3D squared distance, constant LR .001 and the same AdamW settings. No encoder/operator gradient flows during head fitting.

Use the frozen Philox4x32-10 counter recipe, stable graph/chart CDF order and serialization from round 1. Define stage-key strings `M1-round3-coordinate-global` and `M1-round3-commonU-local`; omit arm identity. Counters encode successful update, label/slot, retry and variate. Log attempted/successful updates, event-prefix hashes, distinct edges/endpoints/families, occurrence tails, labels and actual device time. No arm-specific stream, best-checkpoint selection or early quality-based retuning is allowed.

Adequate global exposure requires≥95% support coverage as positive endpoints. For each chart report members, positive-eligible fraction, retained edge weight, no-positive records and≥95% coverage within its positive-eligible endpoint set. A failure makes a negative underexposed rather than a rejection of invertible coordinates. Freeze training/checkpoint roles and report active curves at predeclared fractions without turning intermediate checkpoints into new positive discoveries.

Information accounting keeps preprocessing support, source graph endpoints, producer training, prototype panel, operator/head examples, reference population and query roles distinct. Their known-ID union is counted once; unknown overlap and upstream DINO training remain unknown .1M new support is not a claim that all upstream information comprises 1M records. The unchanged existing A4M native 3D display can be descriptive context, never a matched-information primary comparator.

## 6. One complete discriminator and scoped decisions

Four primary final-checkpoint contrasts are registered: φ versus f and U for **native routing exclusion**1−C; φ-head versus f-head and U-head for **common-U unconditional displayed B15 recovery**. Use paired identity-family resampling with 98.75% individual intervals for the four-contrast 95% Bonferroni family. For each display comparison, the superiority/noninferiority decision is an intersection of its B15/B250/B2000 conditions. Query-family intervals condition on these fitted models/supports; they do not replicate fits or seeds.

Routing utility **R** requires≥10% relative point-estimate reduction in mean excluded source 15 mass against **both** f and U, each paired absolute-difference interval lower bound above zero, and mean/p95 payload each within±10%. A comparator with zero excluded mass cannot be improved by this margin; R fails without division by zero. Incomparable payload makes the routing conclusion unresolved at K16, not a reason to change K after seeing quality.

Local-display utility **D** requires≥.5 percentage-point unconditional B15 improvement against **both** f-head and U-head, each interval lower bound above zero, and the corresponding 98.75% lower bounds above−1 point at B250 and−2 at B2000. All three have exactly equal eligibility. These are retained-fidelity requirements, not an assertion that an interval touching zero proves retention.

Implementation/exposure/cost validity **E** is required for the stages used by the particular conclusion: routing requires producer/operator and route validity; the display conclusion additionally requires head/frame validity and local exposure. Underexposed heads cannot invalidate a correct routing comparison, and a native-routing shortcoming cannot invalidate a common-U display comparison. A useful result is scoped as follows:

| Qualified result | Interpretation and next decision |
|---|---|
| R passes, D fails | Bounded coordinate router improves eligibility at comparable payload; no displayed improvement established. Consider a separately costed routing-only substitution. |
| D passes, R fails | Common-U named views improve with the bounded features. Retain that valid A contract; no native-router claim. |
| R and D pass | Two compatible component findings; native-router/native-head combination remains untested. A new integration card may be considered. |
| f beats U and φ does not beat f | Useful ordinary nonlinear coordinates; the bounded prior is unnecessary for the tested utility. Prefer the simpler successful recipe. |
| φ and f are practically equivalent and both beat U | A useful coordinate transformation; no measured fidelity advantage from the constraint. Compare measured state/work/stability without inventing a geometric gain. |
| Neither learned arm improves U | Archive this two-block/horizon recipe if adequately exposed; preserve a useful identity-head finding independently. |
| E fails, curves remain active or payloads do not match | Implementation-, resource-, optimization- or comparison-limited; do not reject the architecture family. |

R and D are alternatives, not a conjunction needed to recognize useful local or routing work. Global root is fixed and cannot veto a valid local finding. No result automatically spends the remaining 48-hour reserve. Any narrower/deeper result needs a prospective complete replacement card.

Practical equivalence is claimed only if the relevant intervals lie wholly within the predeclared margins:±.5 pp B15,±1 pp B250 and±2 pp B2000 for display;±10% of comparator mean exclusion for routing with comparable payload. Otherwise an inconclusive difference remains inconclusive. An interval spanning zero alone is insufficient.

All primary reports retain the full-reference source-top 15 denominator and fractional source/map cutoff ties. Report C,R,1−C,C−R; conditional R/C only where C>0; B15/B250/B2000 and clipped .01%/.1%/1% full-population budgets, with actual integers. Geometry-only evaluation ranks eligible references in the actual one-frame 3D coordinates. Never pool chart coordinates or retarget source truth to a window.

Regional/tail reports include per-chart occupancy/retained mass, source-density and support-distance cohorts, boundary-margin cohorts fixed without candidate outcomes, worst-decile/zero-recovery rates, source-distance excess, and mean/p95/p99/max payload. Report both family-weighted and record-weighted summaries with distinct labels. Root-filtered recovery uses each native router's eligibility on the same unchanged root and distinguishes coverage from available geometry.

Bounded diagnostics include hidden 32D recovery versus displayed 3D recovery, coincidence/tie mass before and after head/frame casts, constraint activity, parameter/input gradient norms, tanh saturation, operator scale moments and numerical route gaps. On the first 256 training-calibration IDs, record sampled Jacobian singular values and displacement; compare them with the conservative bounds. No sampled panel proves a global native theorem.

Two no-fit routing diagnostics prevent overinterpretation: the existing fresh root-coordinate balanced 16-leaf tree, and the **fixed tangent collapse** B₀=Jφ(0) of the frozen candidate with score‖B₀(u−p)‖². The latter uses one declared origin, not outcome-selected linear fitting; it can reveal that a spatially varying map's routing utility is explained by this particular constant transform. It does not replace the strongest free-coordinate or U comparison. Neither diagnostic opens an extra uncorrected discovery claim or adds a fourth head.

## 7. Precision and native admission

The common producer retains its inherited FP16-body/FP32-head/FP64-latent policy. The new candidate and free operators use **FP64 weights, dense arithmetic, tanh, residual additions, scores and moments**, with AMP disabled, so no extra FP32 code cast is inserted before φ. Candidate normalization differentiates through the FP64 Gram/abs/max/sqrt operations; abs(0) has derivative 0 and equal maxima choose first index. Effective operator weights are frozen and stored FP64 for serving. Biases are FP64. Both feature differences are formed in FP64 and then cast once to FP32 for the common head; U uses the same difference-then-cast rule. Heads, frames and emitted coordinates remain FP32. This small FP64 network is a deliberate cost risk; scalar FLOPs do not predict device throughput.

The real function defined by the frozen effective matrices must pass the outward-rounded Gram audit in `gram_row_certificate` from the reference. For each represented-weight product, expand the rounded value with `nextafter` toward ±∞; accumulate lower/upper dot endpoints with the same outward expansion, take the maximum absolute endpoint, and accumulate each row sum upward. Under finite IEEE round-to-nearest arithmetic this bounds the exact-real Gram row sum of the stored weights. Require its maximum≤1 for all four matrices, and preserve their byte hashes. The 1+2⁻¹² safety margin is fixed before fitting. Ordinary floating-point power iteration is not a certificate. Failure blocks the candidate release; no post-quality rescaling or silent cast is permitted. Even a passed represented-weight certificate does not prove that the rounded forward program is injective.

Before quality admission, port the [tiny reference](round3_checks.py) and check actual kernels: FP64 function/score tolerance 1e−10 relative+1e−12 absolute; selected directional parameter/input gradients within normalized 1e−4; complete producer→operator→FP32-head/frame outputs within normalized 1e−5 against the specified canonical reference. Include zero-output initialization and nonzero W/V/b, active/inactive normalization branches, max/abs boundaries with explicit subgradient expectations, positive/negative hard labels, near-coincidence, large finite input norms and saturating activations. At nondifferentiable normalization boundaries use the declared subgradient test, not an inappropriate central-difference equality.

Check finite outputs, all gradient channels, inverse residuals on a fixed small diagnostic panel, and exact same-code ordinary-coordinate equality. Test canonical singleton, reordered/mixed batch and reload placement. **The same canonical record/release must have identical membership**, including ties; a coordinate tolerance cannot excuse batch-dependent chart IDs. Frame/FP32 collision and cutoff-tie audits remain separate from the hidden real-map certificate. Full-FP32 operator arithmetic is at most a fixed-weight diagnostic; changing serving precision would be a newly specified implementation, not an unpriced optimization.

The current pure-Python receipt takes about .076 CPU seconds, checks 16 selected parameter derivatives, the full 32D forward/inverse, four outward-rounded weight certificates and exact-family counterexamples. It has not qualified native tensor autodiff, devices, all parameter directions, AMP, producer kernels or serving latency. No corpus, fitted model, GPU or queue was accessed in this research session.

## 8. Full cost, state and admission

The mandatory roster is **one common producer, two operator fits and three chart-head fits**, plus all three native routers, common-root filtering and complete 3D scoring. No contrast disappears if the candidate is slower. Producer reuse is permitted only by the exact manifest rule above and is charged once in the portfolio while inherited information remains attributed to every descendant.

| Stage | Forecast GPU-stage hours |
|---|---:|
| Native arithmetic and full-roster cost-only pilot | .15 |
| Fresh exact E32-scale producer | .45 |
| Two32,768-update FP64 operator fits | .20 |
| Three16,384-update common-U heads | .30 |
| Prototype selection/encoding, caches, frames, root tree and exports | .15 |
| Exact scoring and bounded diagnostics | .15 |
| Failure/measurement reserve | .40 |
| **Standalone total** | **1.80** |
| **Incremental with exact producer already funded** | **1.35** |

These are forecasts, not measured throughput or an allocation. The whole-roster pilot must measure actual FP64 operator and normalization backward costs, head fits, producer work, reference export and scoring at the specified exposure before quality is examined. Failure to fit defers the card or requires a prospectively smaller complete alternative; it cannot drop f/U heads or reduce one arm's event horizon. Attempted/failed work is charged. Diagnostic continuation, including reruns/extra readouts, stays within the campaign's cumulative 15% ceiling: at most .27 h standalone or .2025 h incremental for this card, including the existing diagnostic spend. The reserve is not permission to exceed that ceiling.

Arithmetic anchors: one operator fit has 35.184 trillion forward dense FLOPs across both endpoints, before backward/tanh/optimizer; its normalization adds 34.36 billion forward FLOPs across updates. One head fit has 5.910 trillion forward dense FLOPs. These counts make the FP64 risk visible and are not a conversion to wall time. Training features can be cached only after the associated operator is frozen.

A complete candidate release retains 3,603,111 learned scalars including the common producer, one operator and one head;3,602,991 participate in root+one-chart placement. With producer/head FP32 and operator FP64, learned weight artifacts occupy 14,479,004 bytes. The common-U product stores both U and candidate prototype codes 16×32×8 each plus 16×13 FP32 frame scalars:9,024 bytes. Add192 bytes for sixteen 3D FP32 root markers and 128 bytes for sixteen uint 64 prototype IDs, totaling 9,344 bytes before metadata/preprocessing/compiled kernels. A native-only router could omit U prototypes, but the tested chart product cannot. The four effective W/V matrices are stored directly; raw optimizer state is unnecessary for serving. Native resident-memory accounting must also include any FP16 body copy, allocator workspace and compiled-kernel state.

Cold root+chart placement is about**7,196,160 dense multiply/add FLOPs**, plus body activations, producer cap,256 FP64 tanhs, sixteen 32D distances, head activations and frame work. This count includes one body/latent/root pass and the new operator/head; it excludes raw-content embedding extraction and fixed preprocessing, which remain separately priced. Reference decoding costs N such placements, not merely one query pass. Native routing reuses cached prototype coordinates and adds no inverse, Gram, JVP or population graph.

At1M references, each 32D FP64 code cache is 256MB and each 3D FP32 coordinate export 12MB. Stream common u; retain support features only while fitting the associated head, and stream reference features directly to coordinates/memberships. The new map scratch cap is 2GiB, separate from existing source arrays/graph, model activations and scorer workspace. Proposed retained artifacts≤.6GiB: final checkpoints/frames, the four root/chart coordinate sets, memberships, scalar diagnostics and manifests. Store no full Jacobian cache. Future CPU allowance≤20 core-hours; prototype search, exact scoring and kernel audits must fit this plus the current shared RAM/disk floors. This research session reserves none of those resources and deletes no shared artifact.

## 9. Recommendation across M1 rounds

Give the **revised round-one intrinsic product/log-vs-tangent card** the first scarce M1 allocation if the portfolio wants a distinct nonflat geometry question; it directly tests whether the same curved code's chart transformation helps and retains strong Euclidean controls. Its larger standalone cost buys a genuinely different hypothesis.

If an exact E32 producer is already admitted, this **round-three 1.35 h incremental card** is the preferred next M1 alternative to the round-two arbitrary coframe. It asks a cheaper, cleaner question about bounded coordinate learning and produces useful routing/local evidence independently. If the portfolio instead prioritizes minimal risk and runtime simplicity, it may reasonably select this standalone 1.80 h card first, acknowledging that it tests an ordinary-coordinate prior rather than curvature.

Keep **round two archived** unless evidence demands spatial variation beyond a simple coordinate map or its declared constant collapse and pays for 48-call routing/finite-rule behavior. A round-three free-coordinate win would strengthen that ordering. A qualified round-one null plus a round-three local or routing gain would move exact coordinates ahead. Strong round-two variation-specific final 3D gains at measured acceptable cost could reverse the archive decision. None of these results exists yet; mathematical cleanliness and measured basemap utility remain separate selection criteria.
