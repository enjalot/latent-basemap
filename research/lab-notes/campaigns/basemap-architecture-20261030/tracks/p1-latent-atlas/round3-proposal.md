# P1 round 3: local capacity feedback into a persistent routing geometry

**Research proposal, 2026-10-30. No corpus experiment, fit or runtime pilot has been performed.** This is one four-hour alternative within the existing 48 GPU-stage-hour portfolio, not an additional tranche. It preserves all round-one and round-two artifacts. The precise question is: **does feeding a fixed-rank source-reconstruction cost into a learned 32D router produce windows that are easier for a fixed amount of local capacity, without sacrificing source-neighbor eligibility or overloading the served windows?**

The paired intervention is the capacity-loss gradient, not another set of experts. Both arms learn the same 32D representation and tree, receive the same original source supervision, start from the same state, and eventually receive identical-sized local 3D heads. The control continues learning its representation, coverage objective and routing; only the capacity gradient is absent. Final memberships can differ. This is not a matched-eligibility decoder experiment, and it does not identify the effect of internal dimension. It also does not move the existing global overview: “coarse placement” here means the internal geometry that determines persistent windows.

## 1. Why this connection, and what it deliberately leaves open

Round 1 asks whether source-trained features improve routing, and separately whether chart conditioning helps at fixed eligibility. Round 2 asks whether conditional *composition* improves fixed-window heads over additive prefix corrections and a shared head. Neither requires local modeling difficulty to change the routing representation. This round adds that feedback through a scalar source-frame approximation error. It uses the additive head from round 2 as a fixed consumer, and does not claim that composition is needed.

A weighted local PCA probe is a cheap, explicit capacity model: a window that lies close to an affine rank-eight subspace is cheaper for that particular model to reconstruct. It is not a surrogate theorem for nonlinear 3D neighbor preservation. The classical local-PCA literature explicitly warns that low reconstruction error can yield nonlocal partitions; this is a reason to retain an independent coverage objective and hard-window checks. [Tipping and Bishop, 1999](https://www.miketipping.com/papers/met-mppca.pdf). Continuous clustering objectives can also trade their graph objective against a downstream task, but soft balance does not establish hard eligibility. [Bianchi et al., 2020](https://proceedings.mlr.press/v119/bianchi20a/bianchi20a.pdf).

The [05:42 evidence update](../../evidence/context-update-0542.md) reinforces the scope: improved local or tight-budget behavior can coexist with broad-budget losses; current-population truth differs from original-target competition; the coverage-selected 1M source has seen a 4M selection pool. Nothing here transfers those results to this router or counts that selection information as free.

## 2. State and forward computation

Use OpenAlex, the actual frozen A4M small neural **3D** root `r(x)`, canonical `x ∈ R^768`, one registered 1M new training support, its already-compatible source graph, and the clean 1M reference population. Root parameters are estimated at 3,546,371 pending export verification. Its 4M fitting exposure is inherited. Record the known identity union of root, PCA, graph, probes, encoder, router and head roles; do not infer a five-million distinct union, and retain unknown upstream embedding-encoder exposure as unknown.

Fit PCA64 on the new training support only. Freeze `t=Pᵀ(x−μ)/s`, with no whitening and `s²=mean ||Pᵀ(x−μ)||²/64`; zero/nonfinite scale stops admission. Serialize the actual eigenbasis and deterministic signs, including any repeated-eigenvalue choice. This takes 49,921 FP32 values. All local heads receive **this same t**, never the evolving learned code. The probe source is `u=t/||t||` for nonzero norm and `u=0` otherwise, with zero counts disclosed. Thus `||u||≤1`; radial information remains available to the encoder/head through t, but is intentionally absent from the probe objective. PCA64 can discard distinctions from canonical768, and per-point normalization can discard radial distinctions from PCA64. The fixed probe metric is Euclidean squared reconstruction of u, not the canonical source-neighbor metric. Only the paired β intervention is information-matched; this encoder cannot be compared with R1's full768-input encoder as a pure architecture or dimension effect.

The routing encoder is

```
g(t) = W2 SiLU(W1 t+b1)+b2             W1:128×64, W2:32×128
z(t) = g(t)/sqrt(||g(t)||²+10^-8)      z:32
s_v(t) = a_vᵀz(t)+b_v                15 binary gates, a_v:32
p_v(t) = sigmoid(s_v(t))              right-branch probability
```

There are 12,448 encoder and 495 gate parameters. After each update constrain `||a_v||≤8`, `b_v∈[−8,8]`. Temperature is one. For training, compute all 15 gates and the 16 leaf probabilities `π_c`, products of branch probabilities; their prefix marginals are `π^ℓ`, for depths 1–4. At serving, take **greedy** right iff `s_v>0` at the visited node, ties left. This is not necessarily the maximum-probability leaf. It defines one ordered four-node path and one leaf.

Each leaf has a training-only probe `(μ_c,U_c)`, `μ_c∈R^64`, `U_c∈R^(64×8)`, `U_cᵀU_c=I`. Set

`d_ic = ||(I−U_c U_cᵀ)(u_i−μ_c)||²/4`.

For frozen probabilities, fit the weighted mean and eight leading eigenvectors of the weighted source covariance, using FP64 accumulation/eigendecomposition and symmetrizing the covariance. Every weighted leaf mass must be at least `10^-4` of training mass; otherwise stop that arm and report the failed recipe. Do not drop a leaf, renormalize surviving leaves or reduce rank. Handle exact eigenvalue ties with a fixed canonical-basis projection/orthogonalization rule, serialize the resulting projector and log the eighth/ninth eigenvalue gap. Require covariance eigenvalues ≥−10^-10 and `||UᵀU−I||_F≤10^-8` in the FP64 fit; numerical failure stops the arm. Round the frozen probe export to FP32 and measure residual/parity drift separately. Never backpropagate through an eigensolver. Probes add 9,216 FP32 values and are not needed to place a new point.

After routing is frozen, fit the same additive prefix head in each arm:

```
h0(t) = SiLU(W0 t+b0)                 W0:64×64, b0:64
e_v(t) = U_v SiLU(V_v[h0(t);t]+b_v)   U_v:64×16, V_v:16×128, b_v:16
y_v(x) = r(x)+B sum_{a in path(v)} e_a(t),   B:3×64
```

All 30 nonroot nodes have a module. There is no chart output bias, bounded residual box, teacher-coordinate average or per-chart output normalization. Initialize every U to zero, biases zero, and W0,V,B independently uniform on `±sqrt(3/fan_in)` with seed 1729, so both heads initially equal the root in every view. Head parameters are 96,992 in each arm. The source t and head capacity are fixed across arms; changed windows, their corresponding local event distributions and the capacity-gradient training history are the remaining differences.

## 3. Exact losses, measures and alternating schedule

Let `w_ij≥0` be the original directed training-graph weights after self/family-positive removal, and `W=Σw_ij>0`. The routing objectives always use this **fixed original measure**, including edges later separated by the router. They never redraw positives until both endpoints happen to share a leaf.

For each routing positive draw `(i,j)~w/W`, draw 16 independent negatives uniformly from all training IDs excluding i, its registered duplicate family and every original positive of i **in either direction**. Use exact rejection/complement sampling. If this complement is empty, the contrastive term is zero for that item, with its probability mass recorded; do not redraw i. Define the sampled contrastive loss

`L_code = E log[1+Σ_(k=1..16) exp((z_i·z_nk−z_i·z_j)/0.1)]`.

This borrows the categorical contrastive form, not the mutual-information interpretation of marginal-negative InfoNCE: our exclusions make the negative proposal anchor-dependent. [van den Oord et al., 2018](https://arxiv.org/pdf/1807.03748).

The multilevel coverage surrogate and point-uniform regularizers are

```
L_cut = (1/4) Σ_{ell=1..4} E_(ij~w/W) [1−π_i^ell · π_j^ell]
m_c = E_(i uniform training) π_ic
L_balance = 16 Σ_c (m_c−1/16)^2
L_entropy = E_i [−Σ_c π_ic log π_ic]
L_cap = E_i Σ_c π_ic d_ic
L_beta = L_code + L_cut + 4 L_balance + 0.01 L_entropy + beta L_cap.
```

Use β=0.25 for capacity feedback and β=0 for the control. Probes are fitted in both arms so their diagnostic information and preparation work are explicit; the control has no derivative from `L_cap`. Both arms still update encoder and gates through all other terms. The balance estimator uses **two independent** uniform-record batches A and B, each of size 1,024: `16 Σ_c (mean_A π_c−1/16)(mean_B π_c−1/16)`. Differentiate both factors. This is an unbiased estimator of the population squared penalty; a single-batch square would add a variance penalty. Entropy and capacity use A. The probe costs d are frozen/cached within a block, with gradients only through π. Scalar loss values can fluctuate, and blockwise SGD is not an EM monotonicity theorem.

The complete fit roster is fixed:

1. One common encoder warm start: 20,480 updates × 1,024 positive items, optimizing only `L_code`. Initialize W1/W2 by the stated fan-in uniform rule, biases zero, seed 1729. Use Adam 10^-3, no weight decay/dropout/batch normalization, gradient clipping at 5, FP32 loss accumulation. The same rules apply below.
2. On the warm code, initialize a full depth-four axis/median tree: largest within-node coordinate variance, axis-index tie break, between-distinct-values threshold nearest equal split, lower-threshold tie break. Initialize each affine gate to that unit axis and negative threshold. Duplicate vectors take the same path. Require each child ≥25% of its parent and each leaf ≥2,048 distinct within-leaf-positive anchors. Failure stops the card's geometric interpretation; there is no hidden alternate initializer. Fit one common soft weighted-PCA probe set.
3. Clone code, gates and optimizer state into β=0 and β=.25. Each receives two blocks of 20,480 successful updates × 1,024 items; recompute its soft probes exactly once between blocks. Also fit one training-only hard-probe set at each arm's saved block-one route for its fixed learning-curve diagnostic; this does not feed back into training. Use the identical original positive/negative event streams and identical independent uniform A/B record draws in both arms. Save the end of block one and block two. Adam state for newly introduced gates starts at zero in both arms.
4. Freeze encoder/gates. Qualify the final **hard** tree: the same child-load and leaf-positive-anchor rules; finite positive edge mass in every actual node; all 16 leaves present. A failing arm is routing-unqualified, not a valid losing decoder. Do not refit or shorten its tree. Fit one rank-eight PCA per **hard** leaf on training rows in each qualified arm; this is the held-out reconstruction evaluator, not a new predictor selected on queries. Seven probe fits total: one shared soft, two intermediate soft, two half-route hard and two final hard. An unqualified half-route has an undefined hard diagnostic rather than an improvised missing-leaf fit.
5. **If both arms qualify**, fit one Hadd head per arm, with 81,920 successful updates × 1,024 positive incidences and five independent negative draws per item. If either route is unqualified, report that routing outcome and do not start a lone consumer fit. Save 40,960 and 81,920. No new soft-routing cycle follows head fitting; decoder gradients do not reach the router. The complete card has exactly two head fits, no Hcomp/shared-head/dimension sweep.

The fixed-window head objective is the round-two revised objective, restated for reproducibility. For node v let `S_v` be its training members, `d_vi=Σ_(j∈S_v)w_ij`, `W_v=Σ_i d_vi`, `W_ell=Σ_(depth v=ell)W_v`, `ω_ell=1/4`. Uniformly shuffle/cycle the A positive `(v,i)` incidences with d>0, draw j with `w_ij/d_vi`, and weight the item by `A ω_ell d_vi/W_ell`. Do not divide by the batch's realized weight sum. For each of five independent negatives draw depth with ω, node with `W_v/W_ell`, anchor **uniformly in S_v**, and endpoint uniformly from S_v excluding self, family and all original positives in either direction. Zero-positive-degree anchors remain in the negative measure; empty complements contribute zero without renormalization. Use `l+=log(1+t+10^-6)` and `l−=log(1+t+10^-6)−log(t+10^-6)`, where `t=||y_v(x_i)−y_v(x_j)||²`.

The head samplers have the same recipe, seeds and count, but **different eligible event distributions** when the final trees differ. Calling those event streams identical would be false. Reuse the verified individual-atom exclusions and importance-weight fixture in [round2-revision-checks.py](round2-revision-checks.py); the new fixture adds routing/probe checks. Log distinct edges, anchors, families and gradient-bearing updates per node. Repeated draws are not new distinct information.

## 4. What the mechanism proves, and what can fail

For a fixed gate v, let α be the probability of reaching it and let D_L,D_R be the expected probe costs under its two child subtrees. Then

`∂L_cap(i)/∂s_v = α p_v(1−p_v)(D_R−D_L)`.

The gradient moves probability toward the subtree that represents this point better with its existing rank-eight capacity. Through `s_v=a_vᵀz+b_v`, that signal changes the internal geometry. All residuals are measured in one frozen source frame, and `U→UQ` for orthogonal Q leaves them unchanged. There is no averaging of incompatible local coordinates. Weighted PCA exactly minimizes the probe block's weighted squared residual at fixed responsibilities; this says nothing about global convergence of the other blocks.

The hard membership derivative is zero almost everywhere and undefined at gate boundaries. We optimize the displayed soft surrogate, not an allegedly exact gradient through hard choices. Let c_i be the **served greedy** leaf and `η_i=1−π_i,c_i`. Then for fixed probes `|Σπ_ic d_ic−d_i,c_i|≤η_i`; and for an original edge, `|π_i·π_j−1[c_i=c_j]|≤η_i+η_j`. Prefix analogues apply at each depth. Report these bounds and measured gaps, weighted by the actual original edge measure for coverage. Uniform soft balance can still put every hard point in the same leaf. Small entropy or a favorable bound does not certify source-neighbor recovery.

The counterexample in [round3-math.md](round3-math.md) places points on two crossing lines. Assigning opposite-axis points to their respective lines gives zero rank-one reconstruction error and perfectly balanced windows, while every nearest neighbor lies across the window boundary. The source proxy can also be flat when all windows fit the same low-rank support. Rank eight may explain dominant variance while missing important low-variance order, and even an exact eight-dimensional reconstruction need not admit a faithful three-dimensional display. These are explicit limits of the proposed transfer, not reasons to omit its decisive control.

## 5. Persistent export, point selection and seams

Serve **F** through the unchanged root and **A** through frozen named prefix views. `place(x,release)` returns root coordinates and the ordered four admissible node IDs; `place_in_view(x,node,release)` returns the node coordinate only if node is on the frozen hard path. Point selection follows that path. `select_region(root_viewport,...)` is explicitly unsupported: a learned source window can have disconnected footprints in the root. A registry listing is not a population-aware region selector.

Freeze canonicalization, PCA, encoder, gate tests/ties, head weights, compilation, chart names and numerical policy in the release. Insertions never refit them or impose arrival-batch quotas. The coordinate registry release and placed-population/index revision are separate. Future singleton/reordered/mixed-batch/reload parity checks are mandatory. No new arrival graph, solver or support lookup is used by placement.

Common initial root coordinates do not prove final cross-chart comparability. Parent/child transitions may use the already-declared training-only similarity fit on up to 256 shared IDs, minimum eight and rank-three/condition <10^8; invalid fit means transition unavailable. Measure held-out residual divided by parent RMS. Sibling seams are N/A without a declared overlap correspondence. Cross-frame motion is N/A unless a common camera/frame is explicitly supplied. This card tests routing/capacity, not seamless zoom.

## 6. One bounded experiment and its decisions

Bind 2,048 unseen development query families and 512 fitted diagnostic queries before cost admission, using the campaign's exact source metric, duplicate-family rules and full-reference tie mass. Verify roles against every known producer before saying basemap-unseen; otherwise label parent-seen/new-head-unseen accurately. Primary queries use the clean1M reference population. Keep fitted-reference and unseen-reference panels distinct. Existing truth is reusable only for identical Q/R identities, metric, roles and ties.

The primary contrast is β=.25 minus β=0 at the final frozen leaf. Define E as the mean held-out **hard-selected** rank-eight reconstruction cost using that arm's training-fitted hard probes; no per-query best-probe oracle is allowed. The held-out target is the query's frozen normalized PCA64 vector u, evaluated by squared Euclidean projection residual divided by four. The query never updates its probe. Probes see only hard training-window members; log that membership count, source-positive-anchor count and covariance spectrum separately from the served reference payload. Define C as eligible full-source-top15 mass under the canonical source metric and complete tie rule. Lower E may reward variance allocation rather than source-neighbor coverage. The primary mechanism claim requires all of:

- E_feedback/E_control ≤0.90 with family-adjusted upper confidence bound ≤0.90. If E_control<10^-8, the ratio is undefined for decision purposes: report a saturated/unsuitable proxy, not an arbitrary huge percentage gain.
- C noninferiority: lower bounds for C_feedback−C_control above −0.5 percentage points at **all four depths**.
- Comparable actual payload: feedback/control mean between .95 and 1.05 and p95/p99 ratios ≤1.10 at all four depths on the same query/reference population, plus disclosed maximum loads. These are direct finite-panel conditions, not guarantees at future density.

This establishes improved held-out approximation at guarded routing/payload in the tested family, not improved source fidelity. A separate supported C gain of ≥0.5pp with lower bound >0, accompanied by payload qualification, is a useful coverage result even if the 10% approximation threshold is unresolved. Label it a coverage finding from the feedback package. A reduction in E alone with C harm or overloaded windows is a tradeoff, not a better-window claim.

Downstream utility is assessed with both mandatory Hadd fits: leaf `R_B15` difference ≥+0.5pp and lower bound >0, with lower bounds above −0.5pp at B250/B2000 at every depth, supports that named utility claim. Compare each head against unchanged-root coordinates **inside its own exact windows**, using identical Q/R/truth/eligibility; C must reproduce exactly for those within-arm geometry contrasts. Across β arms, differing C is part of the routing intervention. Neither cross-arm R nor root-global comparisons are called geometry-only effects. The root-global coordinates are identical across arms and cannot earn a new global B15 gain.

At all depths and both checkpoints retain B15/B250/B2000 and 0.01%/0.1%/1% of **full R**, clipped integer budgets, C/R/1−C/C−R, conditional R/C only where C>0, zero-recovery, inverse budgets including unreachable values, source-distance excess, collisions and source-distance/boundary/family cohorts. Report E median/p95/p99 and its relation to local R; also soft/hard gaps, η, gate margins, empty nodes, rare-positive-node exposure and hard payload tails. Freeze the whole contrast/checkpoint/level family under the campaign family-level interval convention before outcomes. Query-family intervals condition on these fits/support; one seed does not establish seed robustness.

Null and selection rules are explicit. If the **lower** interval bound for the E ratio exceeds .90, the declared 10% reduction is excluded at this horizon; this is not equivalence. An interval crossing .90 is unresolved. Exact proxy equivalence is not tested. Coverage retention requires the stated noninferiority bounds, not an interval merely crossing zero. Report a supported harm when its entire interval is below the harm margin; otherwise failed noninferiority is uncertainty, not demonstrated harm. Missing comparator, failing hard tree, nonfinite probe, insufficient positive-anchor exposure or a failed full-cost forecast respectively produce attribution-, routing-, numerical-, exposure- or resource-limited findings. They do not reject every local-feedback architecture.

If an indispensable arm improves hard E by ≥10% from block one to block two with the ratio's upper bound ≤.90, or head leaf B15 by ≥0.5pp from half to full with supported positive lower bound, flag negative conclusions as optimization-limited. Hard checkpoint E uses the two mandatory training-only hard-probe evaluation fits already counted above. Apply the same 10^-8 denominator qualification to checkpoint ratios. An unqualified half-route leaves that convergence check unresolved. Any continuation examines saved state within the existing 0.4h reserve; no extra fit horizon or coefficient/rank sweep is authorized. A useful capacity/coverage result can remain worth a later explicitly selected comparison even when local 3D utility is uncertain.

## 7. Complete costs and future admission

Counts include biases; one multiply plus add is two FLOPs. These are analytic upper bounds, not measured throughput.

| State/work | Per arm or shared quantity |
| --- | ---: |
| Encoder plus tree | 12,943 trainable/served values |
| Local head, training graph | 96,992 parameters |
| Local head, exact compiled serving form `C_v=B U_v` | 67,520 values; 12,608 active per leaf |
| New served state, encoder/tree/head | 80,463 values; 321,852 FP32 bytes |
| Complete root/PCA/new weights | 3,676,755 values; 14,707,020 FP32 bytes |
| Probe state, training/evaluation only | 9,216 values; 36,864 FP32 bytes |
| Active new served parameters per point | 25,188 |
| Extra dense serving arithmetic, root/PCA excluded | 49,792 FLOPs for leaf **or all four prefixes**, plus activations/gates/dispatch |

The complete path includes the common PCA's 98,304 dense FLOPs and actual root inference; no head-only timing substitutes for it. Compilation is real-arithmetic exact, with future FP32 parity/ranking checks required. A balanced tree's all-prefix payloads sum to 15R/16 per query, fifteen times one leaf's R/16. Place/score all four levels in the forecast. Four local coordinates plus root/IDs/postings require about 84 bytes per record before indexes and metadata: 8.4GB at 100M. A K16 screen does not solve that density's window resolution.

The common warm start plus two routing arms total 104,857,600 graph-positive items, 1,677,721,600 contrastive negative draws, 167,772,160 additional uniform calibration-record draws, and up to 2,055,208,960 encoder endpoint occurrences before reuse. Dense encoder forward work is approximately 50.51TFLOPs, excluding all-gate probability work and backward. Two heads total 167,772,160 positive items, 838,860,800 negative draws, and up to 2,013,265,920 endpoint occurrences, about 66.74TFLOPs of unfused dense forward arithmetic. Head source/root gathers alone can approach 539.6GB without reuse; routing t gathers about 526.1GB. Probe passes, eigensolvers, original graph masking, kernel dispatch and backward/optimizer must be timed separately.

| Standalone planning slot | GPU-stage hours, ceiling |
| --- | ---: |
| Cost/validity pilot and common preparation | .25 |
| Shared encoder warm start | .35 |
| Two routing arms plus seven required probe fits/caches | .90 |
| Two full Hadd fits | 1.30 |
| Complete projection, exact profiles and serving parity/latency | .80 |
| Bounded diagnostics/failed-attempt reserve | .40 |
| **Whole card** | **4.00** |

Companion envelope: 24 CPU-core hours, peak host and GPU allocations each ≤4GiB, new retained state ≤1.5GiB, reconstructible scratch ≤1.5GiB. Existing source arrays are streamed, not copied. A t/root cache is 268MB at1M; soft memberships and cached probe errors are 64MB each per current arm; weighted covariances are small but their accumulation scans are not free. Stream one arm at a time and reference coordinates rather than retaining redundant full matrices. Existing graph/truth storage remains attributed and subject to future available-resource admission. Both-direction positive exclusion needs an exact incoming-edge index if the compatible graph lacks one: charge its scan and, for 32-bit row IDs, at least `4|E|+4(N+1)` bytes of reverse adjacency/offset state, using the actual edge count. This is a derived index of existing supervision, not permission to build new neighbors. Include it in peak/scratch accounting; do not approximate the exclusion rule to fit memory.

**Future prerequisites, not work authorized now:** measure 192 real updates for the common code, each routing arm with its true calibration/negative sampling and backward, and each local head with exact event generation. Reset pilot states. Time a full weighted-probe pass/eigensolver extrapolation, original-graph masking, 65,536-row complete compiled all-prefix placement, and 128-query×65,536-reference exact scoring at every requested depth. Validate sampler fixtures and cache/compile parity. Forecast the entire roster, checkpoints and controls with 1.25 headroom, including required new exact-truth work if cache bindings differ. If it cannot fit the whole card, defer it; do not run only the feedback arm, silently drop its consumer, or call short exposures a family rejection. Failed attempts count toward four hours. Incidental diagnostics have a cumulative ≤15% ceiling; the .40h reserve fits it.

Standalone and incremental **admission ceilings both remain four hours**. Reuse is permitted only for exactly matching root checkpoint/preprocessing, PCA fit IDs/eigenbasis/scales, canonical graph/roles and Q/R/truth bindings. Charge those producers once in the portfolio ledger and attribute their full information to both consumers. Record any actual saved preparation time; no speculative discount funds another fit. R1's 2D root/768-input code and R2's fixed-PCA tree cannot be passed off as this trained 3D-root/64-input routing package. New reference projections and the two final routing geometries remain charged.

## 8. Allocation across the three rounds

My first allocation remains the **R1 two-hour matched routing/conditioning screen**, because it can establish whether learned32 features improve useful window eligibility at all and whether chart conditioning survives its constant-chart control. If the owner's unresolved claim is specifically “higher internal dimension,” prioritize the already specified **1.25h learned2-versus-learned32 primary comparison** next, irrespective of new global B15 gain. Its actual dependency is a qualified R1 learned32 code/router with matched event/checkpoint manifests and a complete paired cost forecast. Its causal claim concerns that 768→512→512 family; it cannot be reused as a dimension result for this new 64→128 encoder. Total 3.25h, with remaining P1 time returned rather than spent on unregistered controls.

The eligible learned32 producer is precisely the R1 revised `768→512→512→32` code at 40,960/81,920 successful updates and its **R1 learned32 affine K16 router** at those same router checkpoints, on the frozen 1M support with the A4M **2D** root context. Retain the code's uniform-anchor source-ranking objective, temperature-one distance-softmax loss, total-variance regularizer, training-mean/global-RMS normalization, original ordered positive/16-negative event tape, actual calibration draws, optimizer/precision policy and initial encoder-body state. The matched learned2 fits the same body with a two-value output and the corresponding two-input affine router using that exact recipe, exposure and initialization policy. The R1 prespecified 1,024-update router export/time grid supports its equal-time comparison; its final code/router checkpoints support equal-event comparison. If initial-body provenance or event-tape reconstruction is unavailable, the missing match is unresolved, not assumed.

Changing source/support/roles, the ranking or negative measure, input bottleneck, code normalization, loss coefficients, temperature, training schedule, encoder body or router family requires a **fresh matched pair** for the changed question. In particular, the present PCA64→128→32 code, tree, capacity loss and 3D context cannot replace either R1 width arm. A missing R1 timing grid leaves its equal-time result unresolved rather than manufacturing checkpoints from final weights. No such fresh pair, extra width arm or second new primary is funded inside this four-hour feedback card.

If the owner instead selects **local feedback into coarse placement** as the primary next question, use R1's two hours followed by this four-hour card, replacing R1's deeper joint/dimension card and R2's proposed deeper router. That is the alternative **six-hour P1 schedule**, not 2+1.25+4 hours. This R3 card has no technical dependency on a favorable global map or on Hcomp winning R2; it can also be admitted standalone for four hours. R2's two-hour composition test remains the appropriate alternative if the binding uncertainty is computational allocation at fixed windows. Archive the larger composition model, R1 late-joint model and all extra dimension/probe-rank sweeps until one of these precise uncertainties is selected for a later allocation.

Evidence that would change the order: a qualified R1 result with useful coverage but poor local fitted geometry makes R2 capacity useful; useful routing but a strong correlation between held-out local rank-eight residual and misses makes R3 more compelling; saturated rank-eight residual or gross hard/soft collapse makes this particular R3 proxy unattractive. Those observations guide a future selection and are not facts already established. The strongest surviving claim is that the proposed gradient supplies identifiable, frame-invariant local-capacity feedback at fixed served head capacity. The strongest objection is that its source-space rank-eight proxy may optimize a property unrelated to the available 3D head's neighbor fidelity.
