# M1 revised: bounded curved codes, fixed windows and a causal chart test

**Proposed research card, not admitted.** This revision answers the [independent review](../../reviews/m1-curved-geometry/round1-review.md), incorporates the [03:36 evidence update](../../evidence/context-update-0336.md), and supersedes the experimental specification in the frozen [round-1 proposal](round1-proposal.md). The original proposal, mathematics, bibliography and manifest remain unchanged. No GPU, model, corpus, queue or protected outcome was accessed. New work consists of two bounded synthetic CPU fixtures and this specification.

The surviving claim is narrow: a bounded E16×H16 code might improve persistent window coverage at matched payload, or supply a useful local coordinate feature for a finite 3D decoder. It must beat fresh Euclidean controls. Source embeddings are not assumed hierarchical. Hidden ranks, tree theorems and low-dimensional latent covariance do not establish displayed recovery. A negative result can still leave a useful Euclidean learned router or shared chart decoder.

## 1. Architecture and exact serving contract

All three fresh arms use canonical 768D inputs, the same current small residual body (width 1024, neck 768, two residual blocks), and the same final body LeakyReLU(.01), replacing the collision-prone ReLU in every arm. A 1024→32 head emits `(e,a)`, each width 16. Let

\[
v=4\tanh(\|a\|/4)a/\|a\|,\qquad v(0)=0.
\]

The cap is **intrinsic origin-tangent radius ≤4 in fixed kernel units**, not `4/sqrt(c)`. In real arithmetic it is strict; floating-point tanh can saturate at 4. Consequently `sqrt(c)||v||≤4 sqrt(c)≤4`. The body uses the inherited FP16 AMP policy; the latent head and root/chart dense layers use FP32. Cast raw `(e,a)` to FP64 **before** evaluating the cap, curvature and geometric primitives. A cast cannot restore precision already lost in the body/head. Audit those collisions separately. Root inputs are `[e,v]` cast to FP32.

| Arm | One scalar, initialized value | Hidden squared distance | Native chart feature before its token |
|---|---|---|---|
| E32-scale | `beta=.25+3.75 sigmoid(eta)`, beta=1 | `||e_i-e_k||²+beta²||v_i-v_k||²` | `[e-e_p, beta(v-v_p)]` |
| E32-radial | `c=.01+.99 sigmoid(kappa)`, c=.25 | `||e_i-e_k||²+||w(v_i)-w(v_k)||²`, `w(v)=sinh(sqrt(c)||v||)/(sqrt(c)||v||) v` | `[e-e_p,w(v)-w(v_p)]` |
| E16×H16 | Same c parameter/range/init | `||e_i-e_k||²+d_Hc(v_i,v_k)²` | `[e-e_p, PT_(Exp(v_p)→o) Log_(Exp(v_p))(Exp(v))]` |

E32-scale strengthens the original E32 control and exactly matches the one-scalar parameter count. It does not assert that a bounded scalar exhausts all scale explanations. The radial control has intrinsic radial Jacobian `cosh(sqrt(c)r)` versus 1 for hyperbolic Exp, while both have transverse `sinh(sqrt(c)r)/(sqrt(c)r)`. At dimensionless radius 4 the radial values are 27.308 versus 1 and the transverse value is 6.822. A result against this warp is a result against this particular warp.

The root decoder is 32→128 SiLU→3. There are K=16 prototype IDs, chosen once by deterministic source-space farthest-first on a fixed 32,768-row training subset, then encoded separately by each arm after global fitting. Each prototype stores e in FP32 and **capped origin-tangent v in FP64**, not a rounded ambient Lorentz point. Tie-breaking uses stable prototype ID. Reconstruct any ambient diagnostics in FP64; serving distance/chart computation uses the tangent-input primitive directly and does not cache Lorentz coordinates.

The shared chart decoder is `(32D feature,8D chart token)→128 SiLU→3`; each chart has a frozen training-fit similarity transform (scale, rotation, translation). Prototypes, routing and encoder are frozen during decoder fitting. The initial production-form policy is **top-1 membership**. A top-2 membership policy is fully specified for routing diagnostics and a possible later artifact, but no top-2 chart fit or display-quality claim is purchased by the initial card.

```python
def route(x, policy):
    e, v = frozen_encode_with_fp64_cap(x)
    # Metric arithmetic and stable comparisons use FP64.
    d = product_distances_to_16_stored_tangent_prototypes(e, v)
    order = stable_argsort((d, prototype_id))
    members = order[:policy.memberships]  # artifact policy is 1 or 2, never inferred
    j = order[0]
    rho = hyperbolic_distance(v, prototype[j].v)  # H arm diagnostic only
    return members, j, d[order[1]]-d[order[0]], d[order[2]]-d[order[1]], sqrt(c)*rho > 1

def project(x, chart_id):
    # Any valid explicit named chart is accepted, including distant charts.
    feature64 = chart_feature(frozen_encode(x), stored_prototype[chart_id])
    return frozen_frame[chart_id](chart_mlp(float32(feature64), token[chart_id]))

def view(query, requested_chart=None):
    # References have already been assigned persistent membership IDs on insertion.
    j = route(query, artifact_policy).primary if requested_chart is None else requested_chart
    return project(query,j), reference_ids_with_membership(j), "all coordinates use project(_,j)"
```

The radius flag at `sqrt(c)rho>1` is **diagnostic only**; it neither excludes records nor changes coordinates. Report flagged payload and source15 mass. An explicitly selected distant chart uses that same function and is flagged; it does not silently substitute root coordinates. Selecting the root is a separate whole-view action that ranks every eligible reference in the root frame. No per-point root/chart mixtures, query-batch context, source-neighbor search or optimization enter placement. Root is contract F and named charts are contract A. The top-2 policy changes stored membership, not this same-frame rule.

## 2. Exact global objective and sampler (R1, R4)

This is a **new fixed-weight recipe**, not an incumbent continuation. It deliberately removes the champion's adaptive negative machinery. For every branch, let s be squared distance in that branch, y∈{0,1}, and

\[
t=\log(1.9328)+.7905\log(s+10^{-8}),\quad q=(1+e^t)^{-1},\quad
\ell(s,y)=\operatorname{softplus}(t)-(1-y)t.
\]

Evaluate softplus stably from logits in FP64. The `1e-8` term is a declared smooth **squared-distance floor**, not an acosh clamp or post-hoc q truncation. It changes the exact zero-distance objective. The derivative is `.7905(y-q)/(s+1e-8)` with respect to s; the original unguarded distance derivative is not the derivative of this revised function. There is no negative tanh cap, rank correction, fog/p90 weighting, graph-weight multiplication at reduction, hard q guard, or model-dependent event weight. Repulsion multiplier is exactly 1, and all other incumbent auxiliary losses are disabled.

| Branch | Distance/target | Event distribution | Reduction and fixed coefficient |
|---|---|---|---|
| Global root | FP64 squared distance between actual FP32 3D outputs; binary y | Global stream below | Mean over all B=16,384 events; coefficient 1 |
| Global hidden | Arm-specific squared distance; same y and exact same pair IDs | Same global stream | Mean over all B; coefficient 1 |
| Scale penalty | Raw e and capped v, before scalar/warp | All 2B endpoint occurrences of the global event batch | Formula below; coefficient 0.001 |
| Chart | FP64 squared distance between actual FP32 3D chart outputs; binary y | Conditional local stream below | Mean over B accepted events; coefficient 1; no hidden/scale loss because code is frozen |

The frozen source graph is the existing A1M graph, with its exact ordered edge records and positive weights w_e>0 checksum-bound in the admission manifest. No source truth is rebuilt. Draw each of 1,638 positive slots independently with probability `w_e/sum(w)` from that list, target y=1. Graph weights affect **sampling once**, never multiply the sampled loss again. Any duplicate/reverse entries in the inherited graph remain explicit entries. Draw 14,746 negative slots uniformly over ordered distinct training-row pairs: uniform i∈[0,N), uniform r∈[0,N−1), j=r+1[r≥i]. A known-positive pair drawn negatively keeps y=0. Audit its incidence; do not resample it based on graph truth. The accepted positive fraction is exactly 1638/16384, not an approximately retained fraction after filtering.

Counter-RNG keys bind `(study-v2, support-manifest, stage, seed42, successful_update, label_role, slot, retry, variate)`. The arm is deliberately absent from pair-event keys. Stage separates global/local streams; retry is only used by the specified local-overlap rejection below. Initialization streams for equal-shaped tensors and four chart heads are shared but separate from pair streams. Do not materialize billions of event IDs. Hash bounded event prefixes and periodic counter positions. The native stream uses Philox4x32-10, a fixed SHA256-derived 64-bit stage key, counter `(update, slot + role*2^31, retry, variate)`, and a 53-bit uniform from its first two output words. Fix little-endian serialization and categorical CDF order by stable graph/chart IDs in the implementation manifest. The tiny event fixture uses keyed SHA256 uniforms to test the **distribution and reduction contract**, not native Philox bit parity; that parity is an admission check.

Run to **161,551 successful global updates**, with a descriptive root checkpoint at 80,776, under a registered H=323,102-step learning-rate horizon inherited from the prior card. Each final initial fit receives 264,620,538 positive and 2,382,231,046 negative events, total 2,646,851,584; root and hidden losses reuse these events rather than adding unique supervision. The initial screen does not restart or compress that LR horizon. Global optimizer is AdamW with betas=(.9,.999), epsilon=1e-8, weight decay=.01 on all trainable parameters, including scalars and biases. At successful-update index u starting at zero, `LR(u)=.001*.5*(1+cos(pi*u/H))` for u<H; there is no warmup or floor, and fitting stops at H if continuation is admitted. If an update is skipped, it does not consume a successful-update index; report attempted updates and skipped/replayed batches per arm. A nonfinite geometry result is a failed numerical gate, not an accepted clamp-and-continue event.

For endpoint occurrences u=1…2B, including repeats, define `M_e=(2B)^−1 sum||e_u||²` and `M_v=(2B)^−1 sum||v_u||²`. Use

\[
L=L_{root}+L_{metric}+.001[(M_e-4)^2+(M_v-4)^2].
\]

Both targets are squared norms of 4 (RMS radius 2); the v target is feasible beneath the radius-4 cap. These are **differentiable batch moments**, not detached EMAs. For one occurrence, `∂L_scale/∂v_u=.004(M_v−4)v_u/(2B)`, and similarly for e. Repeated occurrences contribute additively to the same record's gradient. Detached EMAs are diagnostic only. No per-batch normalization changes inference. Fixed kernel units and this penalty remove an easy exact rescaling gauge, but c is still an optimization parameter, not an identified physical curvature of the population.

Log each factor's contribution to pair distance, encoder gradient norm from each loss, c/beta, raw and capped radius distributions, angular distributions, and cap occupancy `||v||≥3.9`. The cap's radial derivative is `sech²(||a||/4)` and transverse derivative is `4 tanh(||a||/4)/||a||`; small radial gradients can impede learning even if forward values are finite. Audit numerical zero derivatives and final-head collisions separately from geometric coincidences.

## 3. Exact local stream, overlap and exposure (R1)

The initial four heads use **the same frozen E32-scale top-1 memberships**, common source-graph edge list, pair events and decoder/token initialization. Encoder parameters receive no gradients. No global pair filtering is used. The following sampler is specified for either top-1 or top-2 memberships; only top-1 is in the initial head roster.

Let M_i be the set of memberships and `m_ik=|M_i∩M_k|`. For each existing source edge e=(i,k,w_e) with m_ik>0, place a local edge record in each common chart j with mass `w_e/m_ik`. Let `Z_j+=sum_{e in j}w_e/m_e`, `Z+=sum_j Z_j+`. Draw a chart with probability `Z_j+/Z+`, then an edge from its local alias table proportional to `w_e/m_e`. This is exactly equivalent to drawing a retained source edge proportional to w_e and selecting one of its m_e charts uniformly. Inverse multiplicity is already in the event distribution; every accepted event has loss weight 1. Zero-local-edge charts cannot be learned under this definition and trigger an underexposure/admission warning rather than disappearing from reported occupancy.

For negatives, let n_j=|W_j|. Propose chart j with probability `n_j(n_j−1)/Z0`, where `Z0=sum_j n_j(n_j−1)`, then a uniform ordered nonself pair within W_j using its membership ID array. Accept the proposal with probability `1/m_ik`; otherwise retry with the next counter-RNG retry value for the **same negative slot**. The final probability of each accepted `(j,i,k)` is

\[
P^-(j,i,k)=\frac{1/m_{ik}}{Z^-},\qquad
Z^-=\#\{(i,k):i\ne k,\ m_{ik}>0\}.
\]

This follows because each candidate triple has probability 1/Z0 before inverse-multiplicity acceptance. Each eligible ordered pair therefore has equal total probability across charts. For top-1 there is no rejection; for top-2 acceptance is at least 1/2 and expected attempts are at most 2. It does **not** incur the sixteenfold cost of rejecting global negatives into one window. Accepted chart probability is `Z_j−/Z−`, with `Z_j−=sum_{i!=k in W_j}1/m_ik`; there is no need to enumerate all negative pairs to sample it. Positive and negative chart probabilities intentionally differ. Report accepted chart/label counts. A known source edge sampled in the negative role stays negative here as globally.

Each local update has 1,638 accepted positives and 14,746 accepted negatives with an ordinary batch mean. Each head runs **16,384 successful updates**, no best-checkpoint choice: 26,836,992 positive, 241,598,464 negative and 268,435,456 total accepted events. The four heads together receive 1,073,741,824 events. Decoder optimizer is AdamW, LR=.001, constant for this short decoder stage, with weight decay=.01, betas=(.9,.999), epsilon=1e-8; no warmup or scheduler. Head/token initializations and successful-update event keys are identical across heads. Fixed frozen input features permit caching; FP32 casts are part of the tested decoder input.

Global adequate exposure requires ≥95% of declared support as positive endpoints. Each chart additionally reports: total member count; count/fraction with any retained positive incident edge; unique positive endpoints actually seen divided by that eligible count; positive/negative endpoint occurrence distributions; graph weight retained; attempts/accepted negatives; and no-positive records. Require ≥95% coverage **within each nonempty chart's positive-eligible endpoint set** before interpreting a negative chart result as adequately exposed. The eligible fraction itself may be poor and must not be hidden by this conditional denominator. A failed exposure gate means underexposure, not a curvature rejection. Fixing it requires a new common recipe/horizon, never a candidate-specific resampling rule.

The six-ID [fixture](sampler_fixture.py) and [results](sampler-fixture-results.json) exercise two membership assignments. Each trace has 16 positives/144 negatives with unit accepted weights; top-2 uses 171 candidate draws for 144 negatives. Summing inverse-multiplicity masses recovers each retained positive's original graph weight and exactly unit total mass per eligible ordered negative pair. Direct and grouped reductions of the same event trace agree exactly. Known positives remain in negative roles in all three traces. Enumerated expectations are reported separately from random finite-trace losses; they are not conflated.

## 4. Qualified primitive and its practical limits (R3)

The intended native primitive is the **tangent-input squared-distance and transported-log algorithm** in [primitive_qualification.py](primitive_qualification.py), derived in [round1-revised-math.md](round1-revised-math.md). It avoids evaluating `acosh(-c <p,h>)`, subtracting almost equal materialized ambient points, or dividing by sqrt(c) at the flat limit. FP64 begins before the cap and geometry; prototypes preserve capped tangent values in FP64. The algorithm has a smooth coincidence and c=0 branch, and its same equations are to be used in the native tensor port. A naive FP64 evaluation of already rounded FP32 Lorentz coordinates is explicitly excluded.

The tiny test uses forward dual-number automatic differentiation through the actual primitive and a fixed nonlinear chart, central finite differences for endpoint derivatives, and central/one-sided curvature differences. A separate 90-digit Decimal ambient construction supplies a mathematical reference, independent of the stable formulas. All 145 cases passed, including c=0/.01/.25/1, the origin, exact coincidence, antiparallel points, near-cap points, separations down to 1e-17 in represented inputs, and one 16D case. Results:

| Check | Maximum error / count |
|---|---:|
| Squared distance versus Decimal, relative | 5.69e-13 |
| Transported log versus Decimal, norm-relative | 1.07e-14 |
| Squared chart norm versus intrinsic squared distance, relative | 5.48e-13 |
| Endpoint finite-difference versus automatic derivatives, normalized by max(1, magnitudes) | 9.28e-10 |
| Curvature derivative finite difference, same normalization | 2.22e-8 |
| Ambient tangency / exp-log inverse absolute residual | 1.82e-12 / 5.34e-13 |
| Transport round-trip absolute residual | 1.16e-14 |
| Positive-distance collapse / false nonzero coincidence / nonfinite primal or derivative | 0 / 0 / 0 |
| Deliberate negative-core clamps | 0 |

Relative geometric thresholds were 2e-11, conservative for bounded-radius FP64 subtraction; gradient threshold was 2e-7 with step 1e-5 for endpoints and 2e-5 for c. These are tiny-reference tolerances, not claimed corpus accuracy. At c=0, the automatic curvature derivative of squared distance agrees with the area-squared formula to 8.7e-19. Exact coincidence yields zero feature/distance through the smooth formula, with meaningful chart Jacobians; no rounded acosh input is consulted. Any negative stable distance core is an explicit error, not clamped.

Precision limitations remain visible: 28 of the deliberately tiny distinct input pairs would collapse if their tangent inputs were first rounded to FP32. The qualified FP64 features themselves had no zero cast-collapse in this fixture, but adding a biased toy nonlinear display caused 16 FP64 and 64 FP32 coordinate collisions among the represented distinct pairs. This is expected finite output resolution, not a basemap quality measurement, and demonstrates why a stable hidden primitive cannot promise collision-free displayed geometry. The three-distance toy route probes had no distance ties. Native route ties, displayed ties, chart-input casts, actual decoder collisions and source-rank ties remain required corpus audits.

The CPU script qualifies this bounded reference algorithm and its forward AD. It does **not** qualify an as-yet-unwritten native tensor/autograd kernel, FP16 body, device parity or GPU throughput. Before a future body fit is admitted, the native port must replay the fixture, compare native backward gradients, test cap-gradient branches and canonical singleton/batch/permutation/reload parity, and measure its FP64 cost. These are explicit admission gates charged in the card, not work secretly performed now. Any faster primitive replacing the 25-term entire-function evaluation needs new parity evidence.

## 5. Contrast ledger: representation, routing and flattening (R2, R4)

Three fresh encoders are still required; a fourth full encoder is not. The initial head roster is now exactly four:

| Head | Frozen code | Common membership and prototype IDs | Input feature | What its contrast establishes |
|---|---|---|---|---|
| E-scale | E32-scale | E32-scale top-1; common training prototype IDs | Euclidean scaled displacement | Strong fresh baseline |
| E-radial | E32-radial | Same | Warped Euclidean displacement | A particular radial alternative |
| H-log | E16×H16 | Same | Off-origin transported log | Total code-plus-feature utility against E controls |
| H-tangent | **Same E16×H16** | Same | Ordinary `[e-e_p,v-v_p]` | **H-log minus H-tangent isolates the off-origin feature in this finite decoder/training recipe** |

All four share decoder shape, initialization, tokens, accepted pair stream, updates and alignment-role IDs. Same-code does not make the decoder optimization paths identical; that feature/conditioning effect is exactly what is being tested. A tie or tangent win removes the log-transform explanation while leaving possible hidden-supervision/routing benefits. Common-window comparisons do not test the curved native-window pipeline.

Routing readouts require no extra bodies: score native E-scale, E-radial and H distances; then score the **same frozen H code** under flat distance with gamma=1 and under `||de||²+gamma²||dv||²`. Fix gamma by the ratio of median H squared distance to median tangent squared distance over 32,768 fixed training-only uniform pairs, square-rooted and clipped to [.25,4]; use gamma=1 if the denominator is zero and flag that degeneracy. This is a declared calibration of factor units, not development tuning. Native E32-scale already supplies a learned scale alternative.

Construct a fresh balanced overview tree on the **fresh E32-scale root**, from the same 32,768 training calibration rows. Deterministically bisect each node on its coordinate of largest training variance, at its training median (coordinate index and stable ID break ties), to sixteen leaves; freeze splits. Route unseen rows by those thresholds. This is a strong cheap partition control at matched support; unlike a centroid metric, it needs no second encoder. Its top-1 coverage/payload is descriptive and checked against native metric routers. The retained A4M overview tree remains context, not the causal control. Do not call the new algorithm an exact reproduction of the retained H0 partition if its implementation differs.

For isolated routing readouts, keep E32-scale root coordinates fixed while changing eligibility. If H's router is paired with those E coordinates at serving, new queries need **two bodies**. It is a diagnostic composition, not the single-body deployment subtotal. Native H root routing and native H-window charts require their own complete-pipeline scores; the latter is deferred from the initial card.

Five primary final-checkpoint contrasts are registered: H versus E-scale/E-radial for routing exclusion (two), H-log versus E-scale/E-radial common-window unconditional B15 (two), and H-log versus H-tangent B15 (one). Use paired identity-family resampling with **99% individual intervals** for a Bonferroni 95% family guarantee. Earlier checkpoints, fixed-code scale swaps, fresh overview tree and all top-2 routing results are descriptive conditional diagnostics, not added uncorrected wins. Query-family intervals do not replicate fit/support/seed uncertainty.

For each native router at K16/top-1, the original useful-routing margin remains ≥10% relative reduction of excluded source15 mass versus both learned E controls, with mean and p95 payload each within ±10%. Otherwise the primary claim is inconclusive at this resolution; do not select a favorable chart count after seeing quality. Each total chart contrast seeks ≥0.5 pp unconditional B15 improvement, with no >1 pp B250 or >2 pp B2000 harm. Apply the same .5 pp interpretation to the new log-transform contrast, while reporting its full interval even below that planning margin. The tree can explain away routing utility even when a learned-control contrast is positive; report this openly.

## 6. Radius, routing margins and actual display diagnostics (R5)

The origin cap does not give a useful covering radius. Two allowed points at ±3.9 have H distance 7.8 for c=1 and `S(7.8)=sinh(7.8)/7.8≈156.45`; the cap supremum gives `S(8)≈186.31`. Sixteen prototypes have no proven coverage property. Even a chart of dimensionless radius .5, with S≈1.0422, can reverse a tight neighbor order: q=(.4,0), a=(.39,.08), b=(.482,0) have tangent distances .08062258<.082 but intrinsic distances .08275477>.082. Fourteen closer points turn this into a source15 cutoff failure without a 32→3 bottleneck. Small distortion alone is not a rank guarantee.

If all prototype distances change by at most delta, top-1 membership is fixed whenever `2 delta < d_(2)−d_(1)`. A top-2 **set** is fixed whenever `2 delta < d_(3)−d_(2)`; the primary ordering inside that set still uses the first margin. Product-distance triangle inequality supplies these certificates for an intrinsic movement of at most delta. They are not input-space robustness bounds without an encoder Lipschitz bound. The fixed-code flat/scale routers use their own metric for their margin certificate.

| Audit | Population/weighting | Report before interpreting chart quality |
|---|---|---|
| Prototype radius and S(sqrt(c)rho) | Member records, natural record weighting; separately retained positive-edge endpoints weighted by graph sampling mass | p50/p95/p99/max; flag>1 mass; distinguish common E windows from native H membership |
| Radius at query and true-neighbor endpoints | Full source15 truth, including excluded edges | Whether favorable local bounds actually cover relevant relationships |
| Stagewise source→hidden→tangent→display ranks | Same source queries, references and fixed eligibility; diagnostic hidden/tangent ranks never replace final 3D ranks | B15/B250/B2000 and fractional budgets at each stage, rank margins and cutoff tie mass |
| Flattening distortion | Within-chart sampled source-positive and uniform pairs, with both pair-weighted and record-weighted summaries | Ratio intrinsic/tangent, curvature radius, query-to-neighbor margins |
| 32D→3D loss | Same eligible source pairs; training-only best rank-3 linear tangent residual plus actual shared decoder outputs | Spectrum/residual is descriptive; actual unseen rank/recall determines success |
| Routing stability | Both top-1 and top-2 gaps, metric-specific | Near-tie mass, margin quantiles, perturbation certificates, canonical batch/reload agreement |
| Cap/precision | Global and per-chart records; raw/capped radii and gradient channels | Saturation, clamp/error count, distinct-input code and display collisions |
| Seams and root footprint | Frozen frames, overlap/boundary cohorts defined without candidate outcomes | Displacement, neighbor turnover, p95/p99 payload, marker footprint dispersion and root/chart intermediate-view scores if shown |

Each displayed score uses Euclidean distances in the actual FP32 root or named 3D chart with all references in one frame. Retain B15/B250/B2000 and full-population .01%/.1%/1% budgets with clipped integers; fractional source/map ties; C, R, 1−C and C−R; zero and inverse-recovery tails; source-distance excess; fixed source-density/support-distance and boundary cohorts. Keep fitted and unseen roles separate. Top-2 diagnostic membership alone does not authorize pooling coordinates from two frames. All query/reference roles and the protected reserve remain as inherited; promotion is not assessed.

## 7. Costed initial roster: conditional 2.5 GPU-stage hours (R6)

Identity becomes **M1-curved-atlas-screen-v2**. Use existing MONET A1M training support and source graph, clean1M unseen references and established development/query-family roles. It remains below the old 2M promotion floor. Its body controls are fresh; the untouched A4M native3D and overview are descriptive. The initial study establishes routing/common-window mechanisms, **not a complete native curved A-pipeline win**.

| Stage | Bound and retained output | GPU-stage-hour forecast |
|---|---|---:|
| Numerical port and cost-only pilot | Fixture/native-backward/canonical parity; ≤2,048 attempted training updates per arm, discarded, no evaluation quality read | .10 |
| Three global fits | 161,551 successful updates each; checkpoints at 80,776 and 161,551; all 3 final roots, bounded exposure/gradient logs | 1.25 |
| Common prototypes, code/feature cache, fresh tree | 32,768 calibration rows; final support and clean1M projections; store input manifests and transformations | .15 |
| Four common-window heads | Exactly 16,384 successful updates/head; final head only; accepted-pair counters and exposure | .35 |
| Frames and coordinate export | Up to 4,096 deterministic training members per chart (min 256 or flag insufficiency), similarity-fit frame; six roots (three per checkpoint) and four final chart maps; stage timings | .15 |
| Exact map scoring and diagnostics | Final 3 roots/4 heads, descriptive 3 earlier roots; routing assignments for 3 native metrics + H-flat/H-scaled + fresh tree; top-2 diagnostic only for 5 prototype metrics | .15 |
| Failure/measurement reserve | Includes cold-load and warm {1,32,256,1024} serving, FP64 overhead uncertainty, retries and accounting | .35 |
| **Total ceiling, not a reservation** | Complete roster must fit jointly | **2.50** |

The 1.25h encoder forecast is inherited from approximately 67min/650,874 updates and a 1.5× overhead allowance. The decoder allocation is only a forecast (5.25min/head). Frame-fit IDs are the first up to 4,096 chart members in a frozen training-ID hash order. Use all members if fewer than 256 and flag insufficient support. If the centered alignment has rank below two or a nonpositive fitted scale, freeze the identity rotation/scale with translation to the chart's root prototype marker and flag the chart; never obtain a frame from evaluation rows. This is a chart-wide deterministic frame fallback, not pointwise coordinate replacement. No native-window H or radial head, fixed-c encoder, sphere, attention, second seed, 4M/100M projection or source-PCA router hides in this initial budget. Exact source truth is reused only if IDs/metric/precision/ties match. Otherwise its construction must be added before admission; it cannot silently consume a different budget.

Before any quality outcomes, the cost-only pilot measures body, FP64 metric, local feature-cache, sampling and decoder throughput; separately price map scoring from existing scorer timing/manifests. If the complete roster exceeds the ceiling, prospectively choose **one common reduced global endpoint and one common reduced decoder endpoint for all relevant arms**, reissue the identity/horizons/exposure interpretation, or reject admission. If irreducible scoring/cache/qualification alone prevents the cap, reject rather than dropping a control. Initial inference does not continue automatically under the five-hour follow-up. Equal updates and paired events remain primary; add equal-wall-time descriptions without pretending equal updates are equal compute.

The complete single-body native architecture has 3,586,471 trainable scalars plus 720 prototype/frame scalars = 3,587,191. E32-scale's scalar now matches H. Of the frozen 720 scalars, the 256 hyperbolic tangent prototype values use FP64: network/state subtotal becomes **14,349,788 bytes**, 1,024 bytes above the original all-FP32 subtotal. There are no cached ambient time coordinates. Metadata, training-calibrated gamma/tree splits, 16 IDs, preprocessing and artifact headers are additional; the tree has 15 internal split records. If frame rotations/scales are stored in FP64, add their bytes explicitly rather than retaining this FP32 frame subtotal.

Root+one-chart dense work remains 7,163,392 multiply/add FLOPs; geometry, routing, casts, transcendental/series evaluation, memory and rendering are excluded from that dense count and must be timed. MONET PCA/mean adds about 4.506MiB. Persistent record root+two-chart coordinate caches cost 36B/record before IDs/indexes (3.6GB/100M); the initial top-1 coordinate cache is 24B/record. No source-anchor index is needed. Complete cost starts at the supplied canonical embedding; raw-content encoder cost is additional when applicable.

Future scratch bound is **2GiB for map codes/features/coordinates**, separate from model activations, inherited source arrays/graph and scorer workspace. Three support code caches store e16 FP32+v16 FP64: 576MB for 3×1M rows; four common-window feature caches at FP32 add 512MB; root/chart export adds 120MB for 10×1M×3 floats. Release caches after use. The source-prototype panel is 96MiB. Keep ≤0.8GiB new retained artifacts: final resumable checkpoints/frames, weights-only earlier root checkpoints, necessary clean1M coordinates/memberships, bounded diagnostics and manifests; delete code/feature scratch. Future CPU allowance remains ≤20 core-hours, with peak/source/scorer requirements priced at admission. These are forecasts, not allocations used in this CPU-only research session.

Cold and warm timings include preprocessing, load, cap/geometry, routing, both decoder paths as requested, frame transforms, transfer and serialization. A diagnostic E-root/H-router composition needs two network states/body passes. Automatic E-window routing followed by an H or radial common-window head likewise needs both encoders; an explicitly supplied chart ID only needs the head's own encoder for projection. A native H deployment needs only H plus its native chart head, whose quality is not yet measured. Record these distinct serving products rather than combining the cheapest numbers from each.

## 8. Conditional follow-up: at most 5 further GPU-stage hours

This is unallocated within the shared 48-hour portfolio. Together 2.5+5 is 15.6% of that portfolio, not a commitment. The full spherical/attention branch is removed from **both** cards and from any claimed comparison. Its spherical frame/cut-locus and equal-control chart-width issues require a new specification; the minimal test does not resolve them.

If a minimal mechanism survives, register the strongest relevant fresh E control before follow-up outcomes and compare it with H. Continue both MONET encoders to 323,102 successful updates and fit both on OpenAlex A1M to that same endpoint. At final checkpoints, each space has four decoder variants: E native/common, H common-log, H common-tangent, H native. Here common means that space's selected E windows. This gives both the causal flattening comparison and a **matched native-window E-versus-H pipeline**, at comparable payload. It is a new prospective roster; no result is inherited merely by choosing the E control after the first screen.

Forecast: 2.50h matched continuation/OpenAlex bodies; .70h eight 16,384-update heads and frame fits; .30h clean1M projection/exact scoring; .60h bounded clean4M candidate-growth projection/scoring if existing truth permits; .20h qualification/complete serving; .70h reserve = **5.00h**. All allowances depend on initial measured cost. If clean4M truth or the full roster does not fit, omit clean4M prospectively or narrow the whole matched work roster; keep density transfer unresolved. Fixed-c, second-seed and full-signature fits need a separately admitted substitution, not hidden extra spending.

For candidate growth, preserve original1M source targets in one profile and current-reference truth in a separate profile. No full 69.7M/92.7M run is promised here. Future CPU and retained-artifact ceilings remain 35 core-hours and 1.2GiB, with scratch and inherited source costs separately admitted. Finer K/payload/chart-exposure tradeoffs also need a bounded follow-up: sixteen charts do not establish usable 100M windows.

## 9. Evidence freshness and interpretation

The latest exposed evidence strengthens the native 3D baseline: full-work clean1M B15 gains are MONET +3.237pp and OpenAlex +2.075pp [1.851,2.318]; MONET serving-92,722,800 B250 is 4.883%→8.451%. These were later than the preserved proposal snapshot. They do not substitute for fresh controls under this revised sampler.

The neural A4M 16-window overview at clean1M has source15 coverage 91.16% MONET and 79.60% OpenAlex at mean payload about 62.5k. The native atlas 65,536-support overview is measured on clean262,144 with 73.89%/61.55% and about 17–18k payload. Different support, projection and populations prevent a paired comparison. The native insertion's 192MiB source support and lookup latency do not describe neural inference. Neural 64/256-window results show real exclusion/loading tradeoffs; K16 is an initial mechanism screen, not a solution for 100M browsing.

MONET native local3D-versus-local2D B15 +3.024pp at clean262,144 is a dimension contrast; the global native-root dimension control gives +4.110pp on that population. Neither establishes local3D superiority over global3D. CPU fitted-map crowding and teacher-coordinate evidence remain useful limits, not universal 3D impossibility results. Primary GPU-coordinate versus CPU-density precision paths stay distinct.

Interpret a positive same-code log contrast as useful off-origin features for this decoder/objective; a tangent tie as a learned-code explanation; a routing-only gain as eligibility evidence with complete serving cost unresolved; and a hidden-only gain as surrogate mismatch. Qualified, adequately exposed negative comparisons reject this bounded recipe at its tested work. Unmatched payload, large chart radii, weak local support or unfinished learning curves remain explicit limits, not family-wide rejection. The primary-source bibliography and claim boundaries remain in [sources.md](sources.md).
