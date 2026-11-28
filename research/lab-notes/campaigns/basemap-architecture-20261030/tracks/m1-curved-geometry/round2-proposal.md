# M1 round 2: bounded anisotropic fields for point-selected named views

**Independent second proposal; no execution allocation.** This is a materially different alternative to the constant-curvature product in [round1-revised.md](round1-revised.md). It learns a spatially varying positive matrix field on one common frozen 32D representation. A bounded, fixed segment computation supplies both a routing score and a local feature for a shared 3D decoder. The narrow hypothesis is that spatially varying directional weights can improve source-neighbor coverage or displayed local recovery enough to justify their extra computation.

The field is not assumed integrable. The router does not compute geodesics. A canonical segment makes the feature a persistent pointwise function, but does not prevent folds or guarantee that its Jacobian realizes the proposed metric. Those distinctions are central to the experiment, not deferred technicalities.

This proposal uses only literature, existing reports and tiny synthetic standard-library CPU checks. No corpus arrays, checkpoints, fitted models, new source graphs, queues, protected outcomes or accelerators were accessed. The first-round artifacts remain frozen.

## 1. Why this is a plausible but secondary M1 branch

The [04:06 evidence update](../../evidence/context-update-0406.md) strengthens native 3D as the display baseline: local native 3D improves clean262144 unconditional B15 by 1.948 points in OpenAlex and 3.024 in MONET over 2D, while the corresponding B250 gains are 6.808 and 5.356. Those are specific frozen cohorts, not a universal architecture effect. The dense-reference results still leave substantial fine-neighbor loss. The proposed field therefore has to improve a strong 3D recipe, not win against a deliberately weak 2D display.

Spatially varying metrics can express directional neighborhood costs that a constant Mahalanobis matrix cannot. A single local tensor is cheap to apply, and a fixed three-node segment can expose variation between a record and a prototype without a global layout solve. That gives a reusable function for future arrivals.

The strongest objection is equally concrete: a finite coordinate MLP can learn useful nonlinear coordinates directly, while the field evaluates its network many times and inherits path artifacts. The [mathematics](round2-math.md) supplies a smooth bounded SPD field whose chart feature maps two separated points to the same output. A positive tensor is not a no-fold guarantee. The field should receive no credit merely for hidden distances or attractive terminology.

**Portfolio preference:** retain the revised round-one product-geometry experiment as the first M1 recipe if only one can be admitted. Its intrinsic metric/log interpretation is cleaner, and its causal same-code chart test is already defined. This round-two operator is a credible small substitute or conditional branch when a common E32 producer is funded elsewhere. It is not an additive claim on the 48 GPU-stage-hour portfolio. If no useful variation beyond a simple coordinate map survives, retain the negative finding and the cheaper control.

## 2. Forward computation and state

Canonical input is the same normalized 768D embedding used by the campaign: MONET's existing PCA-transformed DINO input or OpenAlex DenseOn768. Frozen canonical preprocessing and its numerical policy are part of the release. Raw-content embedding cost is outside this map and must be added if relevant.

The common producer is the fresh E32-scale arm specified in round one: width 1024/neck 768 residual body with two residual blocks, final LeakyReLU(.01), 1024→32 head split into e16 and a16, bounded \(v=4\tanh(\|a\|/4)a/\|a\|\), learned \(\beta=.25+3.75\,\mathrm{sigmoid}(\eta)\), and root 32→128 SiLU→3 on [e,v]. Its hidden Euclidean code is \(u=[e,\beta v]\). The producer is frozen before any round-two operator fit.

Set \(z=u/\sqrt{1+\|u\|^2/16}\), giving radius less than four in fixed kernel units. All round-two arms use this same capped code. The smooth cap can compress distinctions and has no source-fidelity guarantee. It changes the operator input, not the producer's existing root output. The producer's information bottleneck is deliberately held fixed: this experiment cannot repair source distinctions already lost in 32 dimensions.

| Component | Shape / definition | Learned scalars in its fit |
|---|---|---:|
| Common producer including root and beta | Existing small body, 1024→32, 32→128→3 | 3,580,708 |
| Field network | 32→64 SiLU→256, reshaped 32×8 | 18,752 |
| Constant linear control | C in R32×32; no bias needed for differences | 1,024 |
| Coordinate-MLP control | 32→288 SiLU→32 | 18,752 |
| One shared chart head plus tokens | (32 feature + 8 token)→128 SiLU→3; 16 tokens | 5,763 |
| Frozen prototype and chart frames | 16×32 prototype codes; 16×13 similarity parameters | 720 |

The field emits \(R(z)\) and applies
\[
A(z)=I+\frac{R(z)R(z)^\top}{1+\|R(z)\|_F^2},\qquad G(z)=A(z)^2.
\]
Its eigenvalues satisfy \(I\preceq A\prec2I\), with \(\operatorname{tr}(A-I)<1\), so \(I\preceq G\prec4I\). Only rank-eight deviations from the identity are available locally. Use low-rank actions; do not materialize 32×32 tensors for each record.

For each prototype p and code z, take the three Gauss–Legendre nodes \(u_\ell=p+t_\ell(z-p)\) and compute
\[
s(p,z)=\sum_{\ell=1}^3w_\ell\|A(u_\ell)(z-p)\|^2,\qquad
\psi_p(z)=\sum_{\ell=1}^3w_\ell A(u_\ell)(z-p).
\]
Nodes are \((1-\sqrt{3/5})/2,1/2,(1+\sqrt{3/5})/2\), weights 5/18,4/9,5/18. This finite operator is fixed in the release; no arrival-dependent solve, quadrature tolerance or neighbor graph enters inference.

The displayed chart is
\[
y_j(x)=T_j\,H_\omega(\psi_{p_j}(z(x)),\,\tau_j),
\]
where H is the shared 40→128→3 decoder and \(T_j\) is a frozen similarity frame. The path from canonical source information to actual displayed coordinates is therefore explicit. Hidden-score improvement is not itself a display result.

**Initializations and simpler controls.** Let Q consist of the first eight standard basis vectors, and \(A_0=I+.1QQ^\top\). This is only an initialization in the learned latent basis, not a semantic claim about source axes. Set the field's last-layer weights to zero and bias to \(R_0=\sqrt{.5}Q\); then \(\|R_0\|_F^2=4\) and A=A0 everywhere. Its first layer uses the fixed seed 42 normal initialization with standard deviation \(1/\sqrt{32}\), zero bias.

Initialize the constant control C=A0 and allow all 1,024 entries to learn. Its score is \(\|C(z-p)\|^2\), and chart feature C(z−p). This is a full linear Mahalanobis control, more permissive in scale and rank than a constant rank-eight field. \(C^\top C\) can become singular; report singular values and collisions rather than assuming strict positive definiteness.

The coordinate control uses
\[
f(z)=A_0z+\frac{g_\theta(z)}{\sqrt{1+\|g_\theta(z)\|^2/16}},
\quad g:32\to288\to32.
\]
Use the same first-layer initialization law, zero output weights/bias, so all three scores agree initially. Its score is \(\|f(z)-f(p)\|^2\) and chart feature \(f(z)-f(p)\). The residual has norm below four. This gives an actual single-valued Euclidean coordinate map with exactly 18,752 learned parameters and 36,864 dense multiply/add FLOPs per network evaluation, matching the field network. It need not be injective, but its induced dissimilarity obeys the Euclidean triangle inequality and is a pseudometric if coordinates collide. It is the strongest cheaper comparator.

The field has genuine extra active arithmetic: three network calls per pair, versus two for coordinate differences; sixteen-prototype routing uses 48 calls versus one new-record coordinate call plus cached prototype coordinates. Parameter parity is not compute parity.

**Precision contract for the future native port.** Preserve the producer's inherited FP16 body/FP32 head and FP64 latent-cap policy. Form u and the new soft cap in FP64, then round z once to canonical FP32; stored prototypes and code caches use that same representation. Construct segment nodes and differences from those represented values in FP64, cast each node to FP32 for the field MLP, and disable AMP in all three operator networks. Cast R to FP64 before its norm, low-rank actions, score and feature sums. The raw R network is still FP32; this cast does not restore lost network precision. Cast the resulting feature to FP32 for the chart decoder. Field weights and Adam state are FP32.

For the linear control, apply represented FP32 C to z in FP64. For the coordinate control, g is FP32, while its residual cap, addition to A0z and endpoint difference are FP64. Cache their prototype coordinates in FP64 and charge the extra prototype bytes. All operator scores and scale-moment reductions are FP64, with gradients propagated through casts; chart/root outputs and similarity-frame state are FP32. No distance-core clamp or approximate square root enters training. This choice stabilizes the small geometry operations while retaining a practical network path. Native batching/kernel reproducibility still needs qualification, especially where a route gap is comparable with numerical variation.

## 3. Persistent navigation contract

Select sixteen common training prototype IDs once, by source-space farthest-first on a fixed 32,768-row training-only panel, using the inherited source metric and stable-ID ties. The panel is selected by a fixed training-ID hash order; the first ID initializes farthest-first. Encode those same IDs through the common frozen producer. A prototype is a stored code, never a future population centroid.

The deployed native policy is top one: route to the smallest tuple (score, stable prototype ID). No oracle chooses the chart using source neighbors. Top-two memberships are not fitted or scored as a display product in this card. A diagnostic can report the second and third margins without adding memberships or pooling candidates.

The release supports:

    root(x, release) -> producer's canonical 3D root
    memberships(x, release) -> [native_top1_ID], score gaps, diagnostic flags
    place(x, ID, release) -> chart coordinate if eligible; otherwise ineligible
    window_registry(release) -> IDs, root prototype markers, frames, metadata
    select_region(rectangle, release) -> unsupported
    switch(record, root, eligible_ID, release) -> canonical endpoint; discrete switch

The scientific common-window heads have a separate, fully declared release policy: membership is nearest prototype under the frozen initial A0 distance. That policy stays fixed across operator fits and all four initial chart heads. Because every head shares the same producer, automatic common-window serving needs only one body, the cheap A0 router, and the chosen feature operator. It is a valid point-selected product, but it does not test the candidate's native router plus native chart together.

Root is contract F; frozen named charts provide contract A under the [navigation contract](../../navigation-contract.md). Newly inserted records cannot move existing coordinates, prototype positions, chart frames or membership functions. Root/chart switches are discrete. Top-one sibling overlap is empty, so same-point sibling transition error is N/A. Arbitrary overview rectangles, continuous zoom and a camera transform between unrelated views are unsupported. Do not subtract unrelated chart coordinates as a seam score.

An explicitly supplied chart ID does not bypass eligibility. A cold native place call computes the full native route, then reuses the selected segment feature. Only a release-bound cached membership for the same canonical record permits the three-call direct placement path. Common-window placement checks its cheap A0 membership first. Report these distinct costs rather than calling every named-chart query a three-call query.

Report each chart's root footprint, source-neighbor boundary mass, overview-neighbor boundary mass and payload tails separately. Frozen root markers do not prove spatial accessibility. Frame fitting uses up to 4,096 training members in fixed hash order, matching the inherited training-only similarity alignment to root positions. Fewer than 256 members, rank below two or a nonpositive fitted scale are flagged; use identity scale/rotation and translation to the root prototype marker for the latter degeneracies. Evaluate any root/chart alignment residual on separate held-out common IDs, normalized by declared root RMS radius; zero radius or ill-conditioning is N/A. Such alignment is descriptive and does not authorize an interpolated camera animation.

## 4. Training recipe and effective objective

All data/support/query roles, source truth, identity-family definitions and protected reserves remain those of the campaign. Initial support is existing MONET A1M and its existing weighted source graph; evaluation references are the existing clean1M cohort. This remains below the historical two-million-support promotion threshold. No new graph or source target is constructed in this research session.

If the round-one E32-scale producer with this exact manifest is already admitted and fitted, reuse it and identify its original cost, labels and checkpoint. Otherwise the initial card includes one fresh producer: 161,551 successful updates, batch 16,384, cosine LR starting .001 on fixed horizon 323,102, no warmup/floor, AdamW betas(.9,.999), epsilon 1e−8 and decay .01. Global loss is the mean root BCE plus mean E32-scale hidden BCE plus .001[(mean||e||²−4)²+(mean||v||²−4)²], using endpoint occurrences and differentiating the moments. The source of that complete frozen specification is [round1-revised.md](round1-revised.md), with the signed-softplus correction in [round1-clarification.md](round1-clarification.md). Its preceding labels/work are inherited information, never counted as free just because its weights are frozen.

For both producer and operators, each accepted global batch has exactly 1,638 positives and 14,746 negatives. Positives are independent draws from the inherited ordered source-edge list with probability proportional to its positive weight; target one, accepted loss weight one. Negatives are uniform ordered distinct support pairs, target zero, including any source edges drawn in the negative role. Graph weights affect sampling once, never multiply the sampled loss again. The common counter stream omits arm identity: fixed Philox4x32-10, SHA256-derived stage key, counter fields for successful update, label role/slot, retry and variate, stable graph CDF order and little-endian serialization as fixed in the round-one specification. Bounded prefix hashes and periodic counter positions audit parity without storing every pair.

Each of the **three operator fits** runs 32,768 successful updates with exactly those same global pair events, common learning rate .001 constant, AdamW(.9,.999), epsilon 1e−8 and decay .01. No encoder gradients flow. Each gets 53,673,984 positive and 483,196,928 negative events, 536,870,912 total. For an event with squared score s and hard target y:
\[
t=\log(1.9328)+.7905\log(s+10^{-8}),\qquad
\ell=\operatorname{softplus}((2y-1)t).
\]
Use the signed stable softplus directly; the inverse-logit positive probability is \(q=1/(1+e^t)\). The score derivative is \(.7905(y-q)/(s+10^{-8})\). No detached floor, rank term, repulsion multiplier, fog loss or distance tanh cap is added.

The operator objective is
\[
L={1\over B}\sum_b\ell_b+.001(M-M_0)^2,\quad
M={1\over B}\sum_bs_b,\quad
M_0={1\over B}\sum_b\|A_0(z_b-p_b)\|^2.
\]
M0 uses the same frozen-code pair batch, is detached, and has the same value for all arms. M is differentiable, adding \( .002(M-M_0)/B\) to each event's score derivative. Units are squared capped-code distances; the penalty has fourth-power distance units and coefficient .001 in those fixed units. This anchors average pair scale without extra field calls. It does not identify a physical metric, control derivative norms or remove every rescaling explanation. Log positive/negative losses separately, M/M0, C singular values, field variation, residual norms and all gradient channels. There is no curl penalty or field smoothness rescue in the initial recipe.

Freeze each operator, then fit **four common-window heads**:

| Head | Input feature | Why it is required |
|---|---|---|
| Field-segment | \(\psi_{p_j}(z)\) | Candidate's proposed chart feature |
| Field-at-prototype | \(A(p_j)(z-p_j)\), using the exact same frozen field | Isolates variation along the segment from a local linear frame |
| Constant | \(C(z-p_j)\) | Full linear Mahalanobis explanation |
| Coordinate MLP | \(f(z)-f(p_j)\) | Actual learned Euclidean coordinates at matched operator parameter count |

All four use the same A0 top-one training memberships, source edges, accepted local pair stream, 40→128→3 architecture, token initialization and 16,384-update horizon. Local positives draw retained within-chart graph edges proportional to their original weight; chart probabilities are proportional to retained positive weight. Local negatives choose chart j proportional to \(n_j(n_j-1)\), then a uniform ordered nonself member pair. With disjoint top-one windows no multiplicity rejection or global filtering occurs. Every update again has 1,638 positive/14,746 negative accepted events with unit loss weight. Known-positive negative draws remain negative. Use mean signed-softplus BCE on squared distances between the pre-frame 3D head outputs, constant LR .001 and the same AdamW settings; no operator/encoder updates. Fit the similarity frames after freezing the heads: their positive scales and rigid transforms do not alter within-view ranks. Each head receives 26,836,992 positive and 241,598,464 negative events.

Report ≥95% global positive-endpoint coverage as the minimum adequate-exposure condition. Per chart, report total members, positive-eligible fraction, and ≥95% coverage within the positive-eligible endpoint set, plus weight mass, occurrence tails and zero-edge charts. Failure means underexposure of this bounded recipe, not a rejection of fields generally. Do not fix it by resampling one arm after outcomes.

## 5. Discriminators, failure cases and interpretation

Five primary final-checkpoint contrasts are registered: field versus constant/coordinate-MLP native routing exclusion (two); field-segment versus constant/coordinate-MLP common-window unconditional displayed B15 (two); and field-segment versus field-at-prototype B15 (one). Use paired identity-family resampling and 99% individual intervals for a Bonferroni 95% family guarantee. This quantifies query-family variation, not uncertainty across fits/seeds/supports.

Useful routing requires ≥10% relative reduction in excluded source15 mass against both learned controls, with mean and p95 payload within ±10%; otherwise comparisons at this K are inconclusive. Useful final-chart improvement is ≥.5 percentage point unconditional B15 with no >1 point B250 or >2 point B2000 harm. Apply the same .5-point planning margin to the same-field segment-versus-prototype contrast. Report full intervals, including small effects, without cherry-picking another budget or checkpoint. A lower confidence bound above zero is evidence of a directional contrast; meeting a practical planning margin should be assessed separately.

For a chart contrast to justify follow-up, require the point estimate to meet its planning margin, its 99% B15 lower bound to exceed zero, and corresponding 99% lower bounds above −1 point at B250 and −2 points at B2000. These are conjunctive superiority/noninferiority gates, not an absence-of-significance claim. For routing, require the 99% lower bound on exclusion reduction to exceed zero as well as the planning margin and payload conditions. Inadequate exposure prevents a negative interpretation even when an interval is narrow.

Keep root coordinates fixed while varying native eligibility to isolate routing. Also report raw A0 routing and a fresh balanced 16-leaf root-coordinate tree: fit split coordinate by largest training variance and split threshold by training median on the same 32,768 calibration rows, with stable ties. These are cheap frozen partition controls. The inherited A4M overview and native 3D maps remain context, not causal comparators. Root-coordinate filtering can explain away a more expensive learned router's usefulness even when one learned contrast is positive.

Every actual map score ranks eligible references by Euclidean distance in one displayed 3D frame. Report the campaign's full-reference source15 denominator, C/R/1−C/C−R, B15/B250/B2000 and clipped .01%/.1%/1% budgets, fractional source/map ties, zero-recovery and inverse-recovery tails, source-distance excess, fixed density/support-distance/boundary cohorts, payload mean/p95/p99/max, and fitted versus unseen roles. Do not replace display recovery by hidden ranks or a pooled union across charts.

The bounded diagnostic panel records field spectrum/trace, radial cap compression, exact latent/display collisions, nodewise variance \(s-\|\psi\|^2\), prototype radius, conservative \(L_A\rho<1\) certificate mass, singular values of the actual chart-feature Jacobian, sampled row curl, three-versus-nine-node disagreement, and top-one margin stability. Weight geometric summaries by records and source-edge sampling mass separately. A sampled benign Jacobian is not an injectivity proof. Derivative diagnostics are capped at 256 fixed training-only records, at most 16 charts, and no outcome-selected expansion. Mathematical differential certificates concern the real-arithmetic operator. FP32 input/network rounding is not covered by those bounds; a certified numerical margin would need a validated roundoff envelope, while observed batch/precision perturbations are only diagnostic.

The [math note](round2-math.md) proves: score bounds \(\|\delta\|^2\le s\le4\|\delta\|^2\); an explicit curl correction to the continuous feature Jacobian; a sufficient local no-fold condition; and a routing Lipschitz certificate that does not assume a false triangle inequality. It also constructs:

- a rotating coframe with flat metric and collapsed line-integral coordinates, motivating the SPD-root gauge;
- a bounded rank-one tensor whose actual three-node routing score violates the triangle inequality;
- a smooth admissible SPD field whose three-node chart feature folds two distinct points together;
- an integrable field equivalent to a direct Euclidean coordinate map.

The fixed path is a convention, not parallel transport or a learned geodesic. The 32→3 decoder still has rank at most three, and all arms share the source information lost by the frozen producer. A field win is evidence for this finite feature/conditioning recipe, not proof that the population possesses a particular curvature or manifold.

Interpret outcomes separately: routing-only gain supports eligibility; common-chart gain without segment-versus-prototype gain supports local linear frames or representation conditioning; an MLP tie favors cheaper learned coordinates; a segment win surviving both simpler controls supports the chosen path feature at tested cost. A complete native routing-plus-chart claim needs the follow-up below.

## 6. Minimal and full architectures, costs and admission

The minimal research roster is one common producer, three operator fits, four common-window heads, and the cheap frozen routing controls. It buys a causal mechanism screen. The full deployable field architecture remains one producer + one field + one native top-one chart head with sixteen tokens/prototypes/frames. The follow-up, not the initial head roster, tests that native composition. There is no sphere, attention, geodesic solver, mesh, source-anchor query index, K64 search, second seed, new source graph or large-density fit hidden in either card.

For one deployed field model, learned scalar count is 3,580,708+18,752+5,763=**3,605,223**, plus 720 prototype/frame values. At FP32 this is 14,423,772 bytes; storing A0's 32 diagonal entries for the common-policy release adds 128 bytes. These subtotals exclude IDs, preprocessing, metadata and artifact headers. MONET canonical PCA/mean adds about 4.506 MiB. The producer is frozen during operator/head training but is still resident learned state and inherited work.

The field network uses 36,864 dense FLOPs/call. A native sixteen-prototype route costs 48 such calls, **1,769,472 dense FLOPs**, plus low-rank actions, node construction, norms and sorting. The selected segment feature reuses its three routing calls. Root+one chart plus body/latent dense work is 7,163,392 FLOPs before the field; native total is therefore about 8.93 million dense FLOPs plus excluded operations. With membership already verified, direct field placement needs three field calls. The same-field prototype feature uses one network evaluation at the chosen prototype plus its low-rank action; optionally caching the 16 FP32 prototype R matrices and FP64 denominators costs 16,512 additional bytes. The MLP control needs one 36,864-FLOP query call and cached 16 FP64 prototype coordinates (4,096 bytes); the constant control needs one 32×32 transform and the same-size transformed-prototype cache. These are additional to their raw prototype state when that state is retained. No per-record matrix field is retained.

Trainable state during each field fit is 18,752 scalars plus gradients/Adam moments; each head fit is 5,763. Active network parameters equal resident operator parameters, but one forward routes through the field weights 48 times. Batch 16,384 training means three field calls per accepted global pair, two coordinate-MLP calls, or one matrix action on a pair difference. The field's 32,768-update stage has about 59.4 trillion dense forward FLOPs before backward and actions; this is arithmetic accounting, not measured throughput.

Future scratch ceiling is 2 GiB for new map caches, separate from inherited source arrays/graph, activations and scorer workspace: two 1M×32 FP32 code caches are 256 MB; four support feature caches 512 MB; five clean1M root/chart exports 60 MB, plus bounded IDs/memberships and calibration. Stream prototypes/chunks and release scratch; do not allocate a 16×N×32 feature tensor or an N×32×8 field cache. Retain ≤.8 GiB of new checkpoints, coordinates/memberships and manifests. A native top-one root+chart coordinate cache costs 24 B/record before IDs/indexes, 2.4 GB at 100M, whose quality and cost are not tested here.

| Initial standalone stage | Complete roster / output | GPU-stage-hour forecast |
|---|---|---:|
| Native primitive/parity qualification and cost-only pilot | All three operators/four heads; ≤2,048 attempted updates per operator, discarded; no evaluation quality | .15 |
| Common E32 producer | One exact 161,551-update fresh producer, or manifest-exact reuse with inherited cost recorded | .45 |
| Three operator fits | Constant, field, coordinate MLP;32,768 updates each | .35 |
| Four common-window heads |16,384 updates each, common pairs/init | .35 |
| Prototype selection, code/features, tree and export | Both support and clean1M, frames and coordinate payload | .15 |
| Exact scoring and bounded diagnostics | One root/four heads, native/control routing, bounded Jacobian panel | .15 |
| Failure and measurement reserve | Whole serving path, memory/precision uncertainty, retries | .40 |
| **Standalone ceiling** | Prospective card; not a reservation | **2.00** |

If an exactly matching producer is already funded, marginal forecast is 1.55 h, but the end-to-end recipe still includes the original .45 h and its supervision. No duplicate allocation is allowed. The producer forecast extrapolates the existing small-body timing with an overhead allowance; operator/head forecasts remain unmeasured. Diagnostic-only work has a hard .30 h ceiling within the 2.00 h standalone total, including relevant reserve consumption. If admitted at the 1.55 h marginal reuse cost, reduce that diagnostic ceiling to .2325 h, preserving the 15% rule. Reserve does not authorize extra arms.

Before any candidate quality read, qualify the native FP64 action/score reduction around represented FP32 field outputs, native backward, exact coincidence, near coincidence, field-parameter gradients and canonical singleton/batch/permutation/reload behavior. Compare the FP64 low-rank core against the reference with fixed identical R values at relative tolerance 1e−10 plus absolute 1e−12; compare the full FP32-network/FP64-core path against the FP64 reference at normalized tolerance 1e−5, and directional parameter/endpoint gradients at 1e−4. Include random nonzero weights, the prescribed initialization, coincidence, antiparallel and near-cap cases. Count pre-existing FP32 code collisions separately. Test stable-softplus/scale-penalty gradients as well as the geometric primitive; the present CPU fixture does not qualify those native paths. Record batch/permutation differences, route-tie changes and displayed ties; a tolerance does not authorize a different membership for the same canonical record. A reproducible serving path is required.

The cost-only pilot includes at most 256 attempted common-producer updates if fresh producer throughput needs qualification, plus the operator/head pilot already charged above; discard pilot states and read no candidate quality. Measure the complete roster: body, sampler, low-rank field, cache/export, all required controls/heads, map scorer and cold/warm serving at batches 1/32/256/1024. If the total exceeds the ceiling, prospectively reissue common horizons for all corresponding arms and exposure interpretation, or reject admission. Never drop a control after outcomes or silently omit source-truth/scoring costs. Existing truth may be reused only with exact IDs, source metric, precision and tie compatibility.

**One conditional follow-up, ceiling 2.50 h.** If a primary mechanism survives, retain both simpler controls in the native comparison. Fit native MONET heads for field, constant and coordinate MLP. On OpenAlex A1M fit one exact common E32 producer, all three operators and four common-window heads, plus three native heads. This gives ten additional heads total and complete native field-versus-constant/MLP comparisons in both spaces, at the same K/top-one policy and source budgets. Native membership changes the eligible pair distributions, so match accepted counts, objective and horizons rather than pretending those heads see identical pairs. Report the full per-chart exposure and exclusion ledger.

The follow-up's four primary contrasts are native field-minus-constant and field-minus-MLP B15 in each space, using 98.75% individual intervals for a Bonferroni 95% family guarantee. Use the same interval level for each contrast's conjunctive B250/B2000 noninferiority gates, the same planning margins and payload comparability. OpenAlex common-window mechanism replications are descriptive transfer checks in this bounded card. Do not choose the cheaper or weaker comparator after seeing native outcomes.

Forecast: .45 h OpenAlex producer + .35 h three OpenAlex operators + .90 h ten heads/frame fits + .35 h clean1M projection/scoring + .15 h native qualification/serving + .30 h reserve = **2.50 h**. The roster is prospective; whole-roster measured admission applies again. At most .375 h diagnostic-only work fits inside this ceiling. No density growth, K expansion, second seed or producer continuation is purchased. Support/exposure and strong-control failures can block interpretation. Future CPU construction/scoring allowance is ≤20 core-hours initial and ≤20 additional follow-up, priced from existing scorer requirements before admission; source and GPU costs remain separately visible.

The 2.00+2.50=**4.50h maximum** is an alternative use within M1's previously proposed 7.50 h track envelope and the portfolio's 48 h total, not an extra 4.50 h. Combining rounds requires an explicit portfolio substitution and shared-producer accounting. This card does not resolve million-to-hundred-million reference density, usable fine-scale chart sizes, arbitrary overview-window selection or representation quality under a different embedding family.

## 7. Primary reading and present evidence

The mechanism is informed by [local Riemannian metric learning](https://papers.neurips.cc/paper/4539-a-geometric-take-on-metric-learning.pdf), [decoder-induced latent metrics](https://arxiv.org/pdf/1710.11379), [Neural Jacobian Fields](https://arxiv.org/pdf/2205.02904), [gauge-equivariant mesh processing](https://arxiv.org/pdf/2003.05425), and [cheap approximate latent metrics](https://proceedings.mlr.press/v151/arvanitidis22a/arvanitidis22a.pdf). The [claim-level bibliography](round2-sources.md) records equations, assumptions and transfer limits; these papers do not establish basemap recovery for this proposal.

[round2_checks.py](round2_checks.py) and its [receipt](round2-checks-results.json) qualify only bounded synthetic FP64 algebra: 43 tiny cases, one actual 32→64→256 forward, forward-AD versus finite-difference agreement below 8.25e−10, no nonfinite/bound failures, and explicit fold/triangle counterexamples. No source quality, optimization adequacy or production throughput has been measured. The most useful next evidence is the bounded common-code field-versus-coordinate comparison, not a larger geometry story.
