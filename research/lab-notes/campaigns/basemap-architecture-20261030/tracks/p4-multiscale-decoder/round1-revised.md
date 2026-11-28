# P4 revised: test display-driven code learning before a continuous decoder

**Proposed, not admitted. Revision after the independent R1–R7 review, October 30, 2026.** The original [proposal](round1-proposal.md), [math](math.md), [sources](sources.md), [checks](cpu-checks.json) and [submission receipt](round1-submission.md) remain unchanged. This document supersedes their experiment card and the mathematical statements corrected below. [Response table](round1-response.md) maps every objection to a repair.

The first useful question is whether a small residual encoder benefits from the gradients of the geometry actually displayed. Test three complete arms at a single fixed global state: **J**, whose 32D code receives display and latent gradients; **C**, whose code continues learning from the same latent events but stops display gradients at the code; and **R_HX**, a direct residual with access to both the frozen parent neck and raw input. Keep the native parent as the incumbent at every scored budget. The screen asks for at most **2.5 GPU-stage hours**, contingent on a complete cost forecast. It no longer spends that envelope on four partly discriminating scale experiments.

J–C identifies the effect of this training-path intervention, including its downstream change to the decoder's inputs. J–R_HX compares the bottleneck architecture with a strong direct residual. Neither identifies the benefit of the latent Euclidean auxiliary objective; that requires a separately matched lambda=0 comparison. A fixed-state residual can be useful even if the bottleneck, auxiliary loss and continuous conditioning add nothing. Continuous scale, named-window utility and the larger hypernetwork remain separate follow-ups.

## Updated evidence and the inherited baseline

The [03:36 context update](../../evidence/context-update-0336.md), full [independent review](../../reviews/p4-multiscale-decoder/round1-review.md), and exposed [batch-2 report](../../../basemap-universality-capacity/batch2/report.md), timestamped **03:42:53 UTC** when read, were read. These updates follow the original 03:23:44 snapshot; the historical proposal is not rewritten.

Native small-body A4M 3D now has a completed primary clean1M improvement in both sources: MONET B15 +3.237 pp and OpenAlex +2.075 pp at 650,874 updates. The updated CPU density report includes MONET serving92,722,800: B250 4.883%→8.451%, zero B15 95.801%→87.793%. Those density coordinates/arithmetic and populations remain distinct from the primary GPU-coordinate comparison. They strengthen the native 3D incumbent while leaving poor absolute fine recovery at full density.

Two different overview systems must remain separate. The retained neural 2D overview's 16-window source15 coverage at clean1M is 79.60% in OpenAlex and 91.16% in MONET. The native atlas overview's 16-window coverage at clean262K is 61.55% and 73.89%, with different fit support, insertion and population. P4 cannot claim a better router by beating the latter while ignoring the neural parent. The 64/256-window neural results in the update also show that fixed chart count and fixed payload are different questions. Sixteen charts at 100M is not a demonstrated useful loading policy.

MONET native local-window 3D–2D at clean262,144 is now B15 +3.024 pp, versus +4.110 pp for the separate native-root dimension contrast. This does not establish that local3D beats global3D. These are anchor-insertion results, not learned P4 insertion. In the context update, OpenAlex detail and overview-partition quality remained pending.

The initial parent is **MONET A4M small native d=3, seed42, 650,874 updates**, using its unchanged preprocessing and frozen 768D neck H(x). Its concrete checkpoint identity must be bound from the completed production manifest at future admission; no weights were opened here. Exposed registration and fit metadata verify the inherited radial kernel is `umap`, a=1.9328, b=.7905. The original parent also used rank-window negatives, negative-loss soft capping and distance-band weighting. The simpler frozen event objective defined below is an explicitly new residual-training recipe shared by all three arms; a gain over the parent alone cannot identify architecture independently of that recipe.

Coordinate MSE, better high-D retrieval, and fitted free-coordinate quality are still insufficient. Earlier direct native-supervision students also lost to their frozen parent after a sampler/objective change. Hence a win over another degraded arm is not a useful result without the incumbent comparison.

## Architecture and exact gradient intervention

For canonical X[B,768], the frozen parent returns Y0[B,3] and H[B,768]. Define the unchanged M1 encoder and decoder:

```
V = leaky(H @ B.T + b, .1)                    # [B,256]
Z = V @ A.T + a + X @ U.T                     # [B,32]
h0 = leaky(Z @ W_in.T + b_in, .1)             # [B,256]
(g,beta_raw) = state_MLP([s,c[3],log(r)])      # 5 -> 64 -> 512
gamma = 1 + .25*tanh(g); beta = .25*tanh(beta_raw)
h1 = h0 + W_h(leaky(gamma*h0 + beta, .1))     # 256 -> 256 with bias
T = W_out(h1)                                # [B,3]
F_w = Y0 + (s*r*rho/sqrt(3))*tanh(T)
```

The screen fixes **w=(s=1,c=0,r=r0), rho=1**. r0 is the RMS radius of the frozen parent about its calibration mean, on 16,384 prospectively selected training-support rows. This does not recenter or rescale P itself. Calibration is fixed by training IDs before development outcomes. At s=0 return Y0 directly, preserving the parent exactly. There is no BatchNorm, dropout, final hard ReLU, expert routing, attention memory or arrival optimization. The decoder consumes a common state for every point compared in one view.

The equally informed direct comparator uses:

```
V_R = leaky(concat(H,X) @ B_R.T + b_R, .1)    # 1536 -> 179
Z_R = V_R @ A_R.T + a_R                      # 179 -> 32, auxiliary only
(g_R,b_R) = state_MLP_R([s,c,log(r)])         # 5 -> 64 -> 358
h_R = V_R + W_R(leaky((1+.25*tanh(g_R))*V_R + .25*tanh(b_R), .1))
T_R = out_R(h_R)                             # 179 -> 3, bypasses Z_R
F_R = Y0 + (s*r*rho/sqrt(3))*tanh(T_R)
```

The auxiliary head is attached **before** R's display residual block. Its latent-only warm start therefore updates the shared input layer and auxiliary head, while leaving the display block, state generator and readout at their declared initialization, as in J/C. This removes an avoidable display-decoder pretraining difference. The former raw-x-only R is dropped from the minimum; it answers a different question about inherited feature access.

| Arm / block | Display gradient | Latent gradient | Warm-start exposure |
|---|---|---|---|
| J encoder B,A,U and biases | Yes | Yes | Shared J/C latent producer |
| J display decoder and state MLP | Yes | No | Initialized once, unchanged by warm start |
| C encoder, copied exactly from J start | **Stopped at Z→display only** | **Yes, every residual-stage update** | Same producer and same copied weights |
| C display decoder/state MLP, copied exactly | Yes | No | Same initialized weights as J |
| R_HX input layer | Yes | Yes | Separate equal-event producer, charged |
| R_HX auxiliary 179→32 head | No | Yes | Same producer as R input layer |
| R_HX display block/state/readout | Yes | No | Same initialization policy, shape-specific weights |
| All parent/PCA/source-encoder parameters | No | No | Inherited upstream exposure only |

J and C each use fresh AdamW states after the shared warm start: optimizer moments, step count and scheduler start are all reset. Their first residual-stage weights, event identities and length scales are byte-identical. Every encoder parameter in C remains in its optimizer and receives latent gradients. C's decoder sees the **current changing code**, detached only for display backpropagation. There is no cached fixed C code and no accidental `no_grad()` around the whole encoder.

```python
for u in range(successful_horizon):
    events = replay(stage='residual', successful_update=u)  # identical across arms
    x_unique, pairs, labels = deduplicate_forward_only(events)
    y0, h = frozen_parent(x_unique)                        # no backward graph
    z = encoder(h, x_unique)                               # encoder graph retained
    y = decoder(y0, z.detach() if arm == 'C' else z, fixed_w)
    ly = clipped_event_mean_bce(y, pairs, labels, length=1)
    lz = clipped_event_mean_bce(z, pairs, labels, length=latent_length)
    loss = ly + .1 * lz
    # R_HX uses its direct readout of V_R for y and its separate Z_R for lz.
    loss.backward()
    optimizer.step()                                      # all arm-trainable blocks
    advance_event_cursor_only_after_success()
```

With an orthogonal Q, the code QZ and a compensated first decoder matrix preserve every output and latent distance. A J–C benefit therefore does not identify a unique semantic rotation of hidden axes. It shows that this gradient path is useful in this parameterization and training regime. J–R_HX is likewise a comparison of complete factorizations, not a dimension-only intervention.

## Complete proposed schedule and exposure ledger

These are design constants, not an authorization to launch. The future admission must bind all paths/hashes and qualify cost and numerics without using development utility to choose a recipe.

**Population and event construction.** Use the existing stream-A 1M support and its existing source graph; no new graph or training source is requested. It is contained in the inherited A4M support. Let M+ be the number of support rows having an eligible positive edge. Each stage cycles a seeded permutation of these anchors; each anchor chooses one eligible graph neighbor uniformly, with binary positive target 1 and no graph-weight resampling. Require at least 999,000 distinct positive anchors, target all nominal 1M where graph degree allows, and publish the exact zero-degree exceptions. An exposure deficit is not repaired by counting negative-only rows. A1M graph endpoints, negative endpoints and calibration rows all stay inside the declared support.

Each update has **16,384 pair events: 1,638 positive and 14,746 negative**. Negatives reuse positive anchors cyclically and choose a uniformly sampled support destination, rejecting the identical canonical ID. Graph neighbors are not silently excluded from negatives; resulting false-negative event conflicts are counted. Positive and negative choices use a counter-based deterministic stream keyed by `(seed=20261030, stage, successful_update, event_index, rejection_index)`, with unbiased integer sampling. Its implementation and digest are frozen before fits. Replaying identifiers need not store billions of pairs. J, C and R_HX consume exactly the same logical stream. No arm-dependent mining, moving rank window or adaptive negative refresh is allowed in this contrast.

Within a stage, the same event identities are scored by display and latent objectives; they are two gradient evaluations, not twice as many unique training examples. Repeated pairs retain their multiplicities. Only forward endpoints are deduplicated. There is **one unique state per update**, fixed s=1 in the minimum. The objective is the arithmetic mean over all 16,384 events, not a sum of separately normalized positive/state means.

**Loss and arithmetic binding.** Both objectives use `q(t)=1/(1+1.9328*t^.7905)` and binary BCE with `q` clamped to `[1e-7,1-1e-7]`. For display t=||F_i−F_j||² in the native parent frame; display length is 1, not r0. For latent t=||Z_i−Z_j||²/lz². The exact-zero power branch and FP32 kernel/BCE operations must reproduce the inspected runtime. There is no kernel annealing, pair-specific radius, generalized-Cauchy exponent, correlation penalty, negative-loss tanh cap, distance-band weight, rank-window importance factor or coordinate target. This explicit plain-event objective differs from the parent's complete loss. Source preprocessing, graph, binary-label and kernel meanings stay visible in the manifest.

For each architecture, lz is set once **before its warm start**, using 32,768 fixed training-only negative pairs: `lz = 1.9328**(1/(2*.7905)) * median(initial_code_distance)`, so the median pair has q=.5. J/C share the same value; R's shape-specific initial code gets its own fixed normalization by the same rule. A zero/nonfinite median fails qualification. Do not recompute lz during training or after seeing utility. This controls arbitrary initial code scale without claiming identical latent functions across architectures.

**Initialization and optimizer.** Encoder/hidden matrices use the same declared Kaiming initialization policy with leaky slope .1; state-generator final weights/biases start at zero (gamma=1, beta=0); display readouts use Xavier normal gain .01 and zero bias. Seeds and full initial-state hashes are bound. This is an initialization prescription, **not a collision-recovery guarantee**; the fixture below shows its limitation. All new parameters use AdamW lr=.001, betas=(.9,.999), eps=1e-8, weight decay=.01; no gradient clipping. Warm start uses constant lr for 1,024 successful updates. Residual-stage lr follows the common cosine horizon **650,874 successful updates**, with the screen stopping at its registered prefix. Training forwards and losses are FP32 in this first design; using AMP would be a separately qualified execution revision with fresh cost. Canonical serving evaluation is FP32 regardless.

| Stage | Production runs | Successful updates per run | Positive / negative events per run | Learning and branching |
|---|---:|---:|---:|---|
| Training-only scale/init and cost qualification | One common qualification plus shape-specific timing | No production updates | Fixed bounded fixtures/calibration IDs | Discard pilot-updated weights; no development outcomes |
| J/C latent producer | 1 | 1,024 | 1,677,312 / 15,099,904 | L_latent only; encoder updates, decoder untouched |
| R_HX latent producer | 1 | 1,024 | 1,677,312 / 15,099,904 | Input/auxiliary head updates, display path untouched |
| J, C, R_HX residual stages | 3 | 161,551 each | 264,620,538 / 2,382,231,046 | L_display+.1 L_latent; only J/C display-to-code stop differs |
| Intermediate observation | Included in each fit | At 80,000 | Prefix: 131,040,000 / 1,179,680,000 | Same saved scientific checkpoint; no restarts or outcome-driven LR changes |
| Final projection, exact scoring and invariance | All 3 plus frozen parent | None | No training events | Same query/reference identities and canonical arithmetic |

Each descendant inherits 1,024 latent-only plus 161,551 residual updates, 266,297,850 positive event uses and 2,397,330,950 negative event uses across the two stages. In the residual stage each pair contributes to both losses. Shared J/C warm production is paid once in the portfolio ledger but is disclosed in **both** descendants' exposure. R's separate producer is paid in full. The parent itself contributes its inherited 4M graph/training exposure and source/PCA exposure. New supervision on 1M is not a claim that the complete system trained on only 1M.

Record attempted and successful updates separately. A nonfinite value is an execution failure, not silently changed to a valid event or zero gradient; a rejected attempt cannot advance the event or LR cursor. Restart/resume must preserve event counter, RNG, optimizer and scheduler state. Abort the affected complete comparison on unresolved numerical failures; do not run one arm longer until it obtains a favorable score. Per-arm logs include unique positive/negative endpoints, pair multiplicities, source reads, deduplicated forward endpoints and per-block backward work.

**Cost ceiling, in GPU-stage hours:** qualification .10; shared warm producer .15; R producer .15; three fit bounds of .55 each; projection/scoring qualification .25; failure/closeout reserve .20 = **2.50**. These are proposed maxima, not measured times. Frozen-parent forwards are inside each producer and fit; H is recomputed on the fly. The forecast must also include checkpoint, transfer, source-read, observer and projection work, with CPU scoring separately bounded initially at 12 core hours. CPU and storage constraints can prevent admission even when GPU arithmetic fits.

Before the first production fit, cost-only calibration decides whether **all three** 161,551-update arms, both producers and mandatory 65,536/262,144 scoring tiers fit. Remove optional clean1M, scale evaluation or deeper work first. If the target horizon does not fit, an explicitly registered **three-arm common 80,000-update** resource-limited screen is possible only before utility outcomes; keep all arms and the positive-endpoint target, record its smaller exact ledger, and do not call it a settled capacity test. If even that complete comparison does not fit, do not launch a weakened J-only study. The original requested 161,551-update horizon is then unresolved. Equal parameters, pair events and update counts do not imply equal GPU time.

## Reachability, collapse and gradient competition

The actual output constraint is a coordinate box:

`|F_w,l(x)-P_l(x)| < h_w = s*r*rho/sqrt(d)`.

Consequently ||F_w−P||<A_w=s*r*rho, but the enclosing ball is **not** the feasible set. In d=3 with A=1, displacement (.8,0,0) satisfies the ball bound and violates the component bound .57735. The box is tied to the parent axes. Any approximation argument requiring a compatible target must assume its components lie inside the box; for finite preactivations use a strict interior margin, e.g. `max_l |F*_l-P_l| <= (1-eta)h_w`, eta>0, plus an actual decoder-approximation assumption. A norm bound alone is insufficient.

Every pair distance moves by at most 2A_w. Thus, for a desired neighbor n and distractor b,

`||P(q)-P(n)|| - ||P(q)-P(b)|| > 4 A_w`

certifies that no allowed residual can reverse their ordering. Parent distances 10 and 1 with A=1 remain at least 8 versus at most 3. A tighter box certificate sets `L(q,n)=||max(|P(q)-P(n)|-2h_w,0)||_2` and `U(q,b)=|||P(q)-P(b)|+2h_w||_2`; if L>U, repair is impossible. These are sufficient certificates of impossibility, not sufficient conditions for repair when they fail. Shared query motion couples the pair constraints. An RMS calibration radius does not bound unseen parent distances.

For T=R(Z,w), the display Jacobian contains

`J_(F,Z) = (s*r*rho/sqrt(d)) diag(sech² T) J_(R,Z)`.

At s=.05, r*rho=1, d=3, the scalar factor is .02887 at T=0 and about 5.24e-6 at T=5. Latent gradients have no such s multiplier. Lambda=.1 is not a guarantee of balanced influence. Moreover, the q clamp makes the derivative zero in the exact-real upper-clamp region

`t <= [epsilon/(a*(1-epsilon))]**(1/b)`.

For the registered a=1.9328, b=.7905, epsilon=1e-7, the distance threshold is approximately **2.46267e-5**; FP32 rounding affects its exact backend boundary. A legal diagonal decoder with nonzero .01 readout gain, r*rho=1 and code separation .001 produces distance 5.77e-6 at s=1, inside this dead zone. Its negative-pair gradient is zero. Code separation 1 gives distance .00577 and a nonzero derivative. The [new scalar fixture](revision_checks.py) and [results](revision-checks.json) check both cases using the actual a/b/clamp formula, including s=.05. This **falsifies** a general recovery claim from small nonzero initialization; it does not qualify a full PyTorch network or FP32 backend.

Future admission therefore requires the same fixture through the actual FP32 module, loss and autodiff, checking both the expected zero plateau and a nonzero escaping direction, followed by training-only initializer diagnostics. No per-query jitter is allowed. If the actual module cannot propagate a finite nonzero gradient on the escaping fixture, fail implementation qualification. If training calibration shows widespread dead gradients, stop this initialization recipe and register a matched initializer/cap/kernel intervention; do not choose rho or weight scale by exposed development recovery. The first small-parent screen cannot identify the cause of the documented 307-distinct-input collision in the separate large parent.

At initialization, 80K and the final checkpoint, use the same fixed training-calibration rows/events to publish:

- Source-verified sampled inversion-gap distributions, both cap certificates, and their fraction among sampled inversions. Verify the desired source ordering directly on these sampled training triples; graph membership alone need not prove that every negative is farther. The sample is not a corpus-wide prevalence estimate.
- Per-state component and norm displacement use, fractions above .95 of each cap, raw |T| quantiles, fraction |T|>3, and code/output Jacobian norm probes. Include positive and negative q-upper/q-lower clamp fractions separately.
- Encoder-block display/latent gradient norms, the weighted ratio `.1*||g_latent||/||g_display||`, cosine/dot product, and the Euclidean-gradient competition proxy `||g_display||²+.1*g_display·g_latent`. Also log `g_display·Delta_theta` for the actual AdamW update, including moment preconditioning and weight decay. The former expression predicts a plain gradient step; it is not an exact AdamW loss-change criterion. For C, compute a bounded diagnostic display gradient without applying it; do not reconnect it to the training optimizer.
- Distinct canonical-input collision groups, latent collisions, decoder saturation and exact parent versus residual equality. Repeated identical source inputs are reported separately.

Flag a negative result as **cap/clamp/competition limited**, rather than evidence against code capacity, if more than 10% of sampled inversions are certified unreachable, more than 10% of sampled negative pairs hit the upper q clamp, more than 10% of displacement components exceed .95 of the cap or |T|>3, or the negative Euclidean competition proxy occurs in more than 25% of probed encoder blocks/updates. In the latter case report the actual AdamW step projection before claiming optimizer harm. These are prospective diagnostic flags, not universal scientific thresholds or a remedy. Report the continuous distributions even below them. Large gradients or an active last-quarter curve also make a short negative screen inconclusive. Any changed cap/initializer/objective gets a separate matched comparison.

The frozen parent has zero derivative with respect to all new weights at s=0. It protects the overview by construction; no parent-anchor loss is needed. It does not protect relationships at s=1, solve detail/latent competition, or improve the fixed router. This is the architectural separation, rather than a growing list of compensating losses.

## Mathematical corrections and the mechanism that survives them

At a fixed state, the squared-distance expansion

`||D(Z+dZ)-D(Z)||² = dZᵀ J_Dᵀ J_D dZ + O(||dZ||³)`

holds locally **within a smooth activation branch**, with the needed bounded second derivatives. LeakyReLU is differentiable almost everywhere, but a displacement crossing a kink need not share one Jacobian or this cubic remainder. Directional derivatives/generalized Jacobians can describe those boundaries; they do not give one universal quadratic metric there. On every differentiable branch rank(J_DᵀJ_D)≤d. Joint learning can alter the directions retained by the display, not increase the local display dimension.

For the standard unclamped radial BCE at t>0, `d ell/dt=b(p-q)/t` and `grad_Fi ell=2b(p-q)*(Fi-Fj)/t` remain valid **only where the clamp and any other loss transformation are inactive**. The chain rule into the code is the path changed by J/C. It is not the full inherited parent's soft-capped, weighted loss formula. Higher latent recovery or lower training BCE alone cannot demonstrate better displayed source ranks.

For a compatible box-interior target `F*=P+r*a*(Z*)`, assume a* is L-Lipschitz, uniform encoder error epsilon_z and decoder function error epsilon_a. Then output error is at most `r*(L*epsilon_z+epsilon_a)`. A target neighbor/distractor margin greater than four times this uniform error preserves the ordering. Existence inside the box, uniform generalization, approximation quality and nonvanishing dense-population margins are all assumptions; no average MSE result supplies them.

Write `F=P+s*r*v(Z,s,c,log r)`, ||v||≤rho. For fixed s,c,Z,

`dF/dr = s * [v + partial_(log r) v]`.

The explicit r cancels the derivative of log r. Thus r→0 **alone** does not force singular global-frame motion. Along a smooth path,

`dF/dt = r*(v+s*partial_s v)*s' + s*r*(partial_c v)*c' + s*(v+partial_logr v)*r'`,

with an additional `s*r*J_v,Z*Z'` only if the code/model itself changes; it does not change in a frozen serving path. Large/unbounded network derivatives or discontinuous state selection remain possible. Local screen coordinates `L=(F-c)/r` have derivative `(F'-c')/r - (F-c)*r'/r²`, which can be singular under zoom even when global F is well behaved. The [tiny check](revision-checks.json) verifies the cancellation on `F=r*tanh(log r)`.

The original high-D-nullspace, vanishing-MSE/wrong-rank, incompatible reflected-teacher, stationary-collapse, bottleneck-collision, simplex-dimension and window-exclusion counterexamples remain valid with these qualifications. Direct source supervision removes independent local **coordinate targets** from this architecture; it does not make inconsistent distance constraints satisfiable. No coordinate teacher averaging occurs. Auxiliary-coordinate optimization remains a separate training-panel diagnostic, with globally indexed U_i and Y_i,w and explicit feasibility penalties, not part of this screen or a serving dependency.

## A separately budgeted test of continuous conditioning

The fixed-state screen proves nothing about varying s. Even keeping the FiLM generator in its shape does not identify useful conditioning when it sees one constant input. Do not label an endpoint gain “multiscale fidelity.” s remains **deformation allowance**.

If a useful residual justifies a scale follow-up, train a conditional J_scale and static S with the same pair stream, successful updates and state allocation. S uses J's encoder plus the same ordinary 256-wide residual decoder and readout, replaces the state generator with an active state-independent `256→64→256` feature residual block, and uses only the external s cap. Its 337,763 trainable parameters remain close to J's 338,339. S is **not endpoint-only trained** in this comparison.

Exactly one state is shared by all events in each update. In successive blocks of four updates assign s=.25, .5, 1, and `s=.05+.95*u_k`, where u_k is a fixed pseudorandom uniform draw independent of pair IDs, frozen before fits. Thus the limiting state law is one quarter at each atom plus one quarter Uniform[.05,1]; report exact finite counts, including any final partial block. J_scale and S both optimize the same per-event mean at these states. If multiple states are later batched, use `sum_w (n_w/n)*mean(loss_w)`, never an unweighted sum of state means with unequal counts. Scale mixture adds no pair budget and is not free in kernel/context cost.

For **each fitted endpoint separately**, compute two zero-fit paths from the identical endpoint displacement `Delta(x)=F_1(x)-P(x)`:

```
F_linear,s = P + s*Delta
F_clip,s   = P + component_clip(Delta, -s*r*rho/sqrt(d), +s*r*rho/sqrt(d))
```

Both have F_0=P and the same F_1, satisfy the same box limit, and require no new learning. The cap projection is continuous but has derivative kinks. A toy with parent scalar coordinates (q,n,b)=(0,.3,.2) in 3D and endpoint shifts (0,-.2,0) gives incorrect top1 for linear interpolation at s=.25 but correct top1 for cap projection. At s=.5 the linear path ties while cap projection remains correct. Beating linear interpolation alone therefore does not establish learned intermediate geometry.

Score the predeclared grid **s∈{0,.125,.25,.375,.5,.625,.75,.875,1}** on identical queries/references. Compare learned and zero-fit paths from J_scale's same endpoint; compare J_scale versus matched S separately. Show full quality profiles against both s and normalized RMS/p95 native movement, rather than assuming equal s produces equal motion. For a movement-matched summary, define target movements from training calibration only and choose path states by the frozen calibration rule, not development quality; preserve grid results and any unreachable movement targets. Fix the contrast family and simultaneous query-family intervals before scoring. Without an affordable matched S fit, a path gain over both zero-fit controls is descriptive and conditioning attribution stays unresolved.

## Finite serving state, windows and cache inventory

The minimum supports two saved global states: `parent/s0` and `residual/s1`, each immutable under a model-version hash. Every global reference is eligible in both. It does not promise a reusable candidate index for arbitrary s. The conditional follow-up supports the nine grid states above; arbitrary in-between s is a transient animation/diagnostic state, requiring reference decoding and either a temporary exact scan or a newly built index. Reusing an endpoint index at an intermediate coordinate state changes the search contract and is not silently permitted.

| Persistent object | Minimum / selected follow-up | Size and invalidation |
|---|---|---|
| Source normalization, PCA, parent/neck weights | Inherited in all arms | Versioned source and parent identity; upstream exposure disclosed |
| New encoder/decoder/state weights, r0/rho/lz | New model version | Any weight/calibration change invalidates dependent coordinates/indexes |
| State registry | 2 global minimum; 9 global scale follow-up | Fixed centers/radii/scales, optional cached FiLM; small state is not the population cache |
| Optional frozen code cache | J/C/M1 32 floats per unique reference | 128N bytes plus 12N parent coordinates; no validity while encoder training continues |
| Optional R_HX hidden cache | 179 floats per unique reference | 716N bytes plus parent coordinates; not comparable to a free 32D cache |
| Saved native coordinate arrays | Each saved state and membership | 12*sum_w N_w bytes in d=3, including overlap duplicates if materialized |
| Candidate index | One per saved coordinate state/membership | Measure serialized/resident bytes and build/load cost; no assumed zero/index reuse |
| Named-window tree and membership IDs | Optional, selected atlas follow-up | Thresholds, halos and every membership list/version; IDs/offsets cost separately |

At the documented 92,722,800 population, a 32D cache is **11,868,518,400 bytes**, parent3D coordinates **1,112,673,600 bytes**, and nine complete native3D arrays **10,014,062,400 bytes**, all before indexes, IDs or source vectors. These are arithmetic illustrations, not an admitted materialization. If only the endpoint is served, none of the other coordinate states is required. New-point placement can always compute P,H,Z,F without a support search; redrawing/searching a reference population is a different workload.

For a selected A follow-up, freeze one **16-leaf longest-extent median-split tree in the declared neural parent's coordinates**, fit on independent training-only alignment/calibration rows. Use deterministic axis tie-breaking and canonical-ID tie-breaking at split values. Each node has a training-defined axis-aligned cell. Route a point by P(x), never by source-neighbor retrieval or current arrivals. For each leaf, declare its center from the cell's finite calibration bounding box and positive radius from the calibration RMS within it. A no-halo core and a single **10% per-axis expanded cell** halo are two fixed membership policies, compared at their actual payload; parent-scale boundary cells use explicit outer unbounded inequalities plus finite calibration widths for halo expansion. Degenerate widths use a predeclared positive global calibration floor, not development tuning. Complete this registry and its hashes before local quality outcomes.

Every point in a named view, query or reference, uses that view's same `(s,c,log r)`. A reference may belong to several halos and have different stable coordinates in different views. A new arrival's membership follows the frozen inequalities, while the evaluation reference population remains fixed. Inference has no fit-time neighbor memory. Window construction, halos and source pair sampling alter exposure and require their own ledger; they are not hidden consequences of the fixed-state screen.

For parent-to-child transitions, freeze `c(t)=(1-t)c_parent+t*c_child`, `log r(t)=(1-t)log r_parent+t log r_child`, and linear interpolation of the registered s values, evaluated on the nine t grid points. These are diagnostic states unless explicitly added to the service registry. Score **a fixed union cohort of the parent/child memberships at every t**, plus a fixed common-intersection cohort, to isolate coordinate deformation. Separately trace the actual active membership/payload and boundary switches. Keep full-source truth and exclusion mass throughout; changing loaded candidates must not masquerade as better geometry.

The A controls remain: full parent; unchanged-coordinate filtering under identical membership; global residual restricted to that membership; conditioned local residual under the same membership. Report C, 1−C, R, C−R, and undefined R/C when C=0. If a later comparison changes count to 64/256 or fixes payload instead, assign a separate population/loading identity and budget; the 16-leaf experiment cannot settle useful 100M loading.

M1 decoding cached Z/Y0 costs about **74,496 dense MAC per reference per state**, so window switch work scales with `sum_w N_w`, not the number of registry entries. Fresh J/C placement is 3,845,888 MAC/point plus 33,088 context MAC per uncached state. R_HX fresh serving is 3,849,538 MAC/point (3,855,266 when computing its auxiliary head), plus 23,232 context MAC/state. These are arithmetic counts, not latency. J has 338,339 trainable parameters; R_HX has **337,297**, 0.308% fewer. Total FP32 model bytes are 15,538,840 versus 15,534,672; R's trainable parameter/gradient/Adam-moment term is 5,396,752 bytes. Parent weights/activations/source reads and candidate-state costs remain outside that optimizer term.

Time cold/warm point placement separately from reference decoding, index build/load, saved-state switching and transient-state exact search. End-to-end placement includes source preparation/PCA, frozen-parent forward, new feature encoder, state lookup, decoder, transfer and any candidate load claimed. On-the-fly H is the default: an optional 1M×768 FP32 H cache costs 3.072GB and a charged producer. C is not entitled to such a changing-code cache during learning. Post-freeze any arm may cache its stated features with the actual state cost. A constant-state FiLM vector can be cached, but that does not cache coordinates or search results.

## Evaluation and interpretation

Use the same **4,096 exposed development queries**, clean65,536 and clean262,144 reference tiers; add clean1M only after cost qualification. Eligibility excludes the union of parent training, residual/warm support and calibration/tree-fitting families, with inherited PCA/encoder exposure explicit. Reuse exact truth only with identical ID/metric hashes. Separate fitted/training, calibration and unseen query evidence. No confirmation/protected reserve is opened. Finite outputs, canonical ordering/singleton/reload parity and exact state/membership hashes precede interpretation.

Retain B15/B250/B2000 and .01%/.1%/1% budgets with exact integer cutoffs and complete ties; zero fractions; inverse-budget tails/unreachable targets; source-distance excess; natural/equal-region and boundary/support-distance cohorts; distinct-input collisions; native movement; and the fixed small-panel RNX/trustworthiness/continuity scope. Query-family intervals condition on this fit and support draw. They cannot establish fit-seed, source-draw or full-density robustness.

The prespecified primary contrast is **J–C at s=1**, with planning useful B15 +.005 and display-relation error −10%. Publish J–R_HX and each arm versus parent regardless of sign, with broader-recall harm flag −.005, zero-recovery harm flag +.01, and p95 source-distance-excess relative flag +.10. Final simultaneous contrast/interval and tail rules must be frozen before production; no composite score or promotion claim. A useful residual requires improvement over the parent on the declared quality/cost tradeoff, not merely a favorable J–C contrast.

- J≈C: no demonstrated display-to-code path benefit at this depth; continuing latent learning is no longer the uncontrolled difference.
- R_HX≈J or better: favor the simpler direct representation, subject to its larger optional serving feature cache. The inherited H path cannot explain away this equality because both received it.
- Better latent geometry/BCE but unchanged unseen ranks: surrogate-to-utility mismatch, not success.
- Cap/clamp/competition flags or incomplete endpoint exposure: recipe limitation; code capacity remains unresolved.
- Useful endpoint residual without scale evidence: retain the fixed-state map and leave conditioning/auxiliary claims open.

Only a selected useful result justifies a bounded continuation. The former **5-hour** follow-up remains a competing request inside the **48-hour total portfolio**, not an automatic allocation. Choose one question: cross-source native3D J/C/R_HX replication at deeper support/work; lambda=0 to credit auxiliary geometry; matched J_scale/S plus zero-fit paths; a fixed-window study with full membership controls; or M2's separate 64D encoder and three low-rank rank-8 conditional blocks. M2 retains the original approximately 3.183M new parameters and 6.619M MAC/point including its frozen parent, and is not added to the minimum. The bounded auxiliary-coordinate panel remains an alternative learnability diagnostic, not an extra free arm.

## Source and verification scope

The unchanged [primary-source ledger](sources.md) distinguishes direct graph training (Parametric UMAP), feature-wise affine conditioning (FiLM), shared weight generation (HyperNetworks), local coordinate conditioning on a known image lattice (LIIF), auxiliary-coordinate optimization (MAC), averaged multiscale affinities (perplexity-free parametric t-SNE), band-limited neural fields (BACON), identity residual paths, and sampling-dependent UMAP objectives. None establishes basemap utility. No new literature claim is needed for the control repairs. The review independently checked the first five relevant method claims and their limits.

[revision_checks.py](revision_checks.py) checks the R_HX arithmetic, exact event ledger, actual-a/b clamp counterexample, box obstruction, zero-fit path counterexample and log-radius derivative. The run used one nice-19 worker, all four thread variables set to 1, empty CUDA visibility, a 10-second limit and 256MiB address-space cap; /proc resident high water was about **12MiB**. It loaded no model, corpus vectors or checkpoint and ran no learning. Actual module/FP32 qualification, corpus diagnostic prevalence, measured runtime and all scientific outcomes remain future work. Original artifacts are preserved byte-for-byte.
