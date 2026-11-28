# P2 round 2 revised — full-input views and a fair local-access discriminator

**Researcher revision after independent review; proposed, not admitted.** Revised October 30, 2026 after the frozen [R2 review](../../reviews/p2-anchor-attention/round2-review.md), SHA256 `35e95d32bdf6ff3a5db138aa8081bbf1049ea748ab5764f8e3c459ad9bc275c9`. Campaign evidence remains frozen at **2026-10-30 04:06 UTC**, including the report snapshot timestamped 03:42:53 UTC; no newer numerical campaign evidence is introduced. The [original proposal](round2-proposal.md), [math](round2-math.md), [sources](round2-sources.md), R1 files and review remain unchanged. This revision supersedes the original funded chart roster and local estimand; §4 and §6 below are authoritative where the old math describes the unfunded 22D head. [Response and verification](round2-response.md) account for every objection. No GPU, corpus, trained checkpoint, source graph reconstruction, queue/controller or protected numerical-role work occurred.

The materially different mechanism is **attention over an information-preserving bank of source-feature views before any 32D compression**, followed by chart queries that can still read that original bank. The first-round architecture could not distinguish any two inputs merged by its initial 32D code. Here every canonical input coordinate survives into the local decoder's available features. That creates a useful representational opportunity; attention must still earn its place against a nearly parameter-and-arithmetic-matched gated MLP, and a full-value conditional gated head.

I recommend this two-root discriminator **in place of**, not in addition to, the first-round two-root screen if its implementation/cost pilot qualifies. Its proposed maximum remains the same **six GPU-stage hours within the aggregate 48 hours**. Round 1 remains a simpler design-closed fallback; neither recipe is entitled to execution.

## 1. Why move the interaction before compression?

A learned 32D code may organize coarse placement while discarding a rare direction needed inside one local region. Additional attention applied only to that code cannot recover the direction. A chart ID can choose among functions, but every fixed-ID chart still factors through the same code. This is an architectural restriction, not evidence that 32 dimensions are empirically insufficient.

The new model makes the displayed overview through a 32D code but gives local views an additional route to the canonical 768D input. Its putative benefits are distinct:

- **Mixer:** content-dependent interactions among full-input views might learn a better overview/code than a gated MLP under the same bank and work.
- **Access:** local heads might use additional source-derived features to improve geometry beyond what the specified p-only decoder learns on the frozen overview code.
- **Decoder:** attention might exploit the available features more effectively than the nearly parameter-matched full-value gated head.

The proposed tests distinguish these questions within the defined model classes. None is established by the injectivity proof alone. A full-input MLP already avoids early compression; a successful access test need not favor attention or prove information loss in p. The two roots both use late compression, so this is not a direct early-versus-late-compression experiment.

Native3D is the relevant contextual baseline. The current evidence includes positive local native-3D dimension changes in both corpora and stronger neural 3D density results. At 6,275,644 OpenAlex references, the reported small A4M 2D→3D B250 change is 9.010%→15.514%, while zero-B15 remains 81.445% in 3D. These motivate a 3D local endpoint and show unresolved detail; they do not validate this architecture. Native support-based insertion, neural pointwise projection, clean1M CUDA profiles and later CPU-density profiles remain different comparisons. Refresh final baselines after the active campaign closes.

## 2. Source-feature representations considered

| Representation | Information and computational issue | Disposition |
|---|---|---|
| One scalar axis → one feature token, as in FT-Transformer | Each of 768 axes can remain available, but axes are not semantic table columns. With two heads, 768 tokens create 1,179,648 attention weights per point per layer, before gradients. | Valid pointwise form; not the affordable initial choice. |
| Contiguous groups of source coordinates | Cheap and potentially injective, but grouping unrelated encoder axes asserts an unjustified structure. | Do not interpret groups as semantic entities. |
| Unrestricted learned `768→1024` view matrix, reshaped to 16×64 | Can adapt to arbitrary source basis changes in its first matrix; no compulsory rank-32 limit, but learned rank loss remains possible. About 787K matrix/bias parameters before mixing. | Concrete alternative, larger than needed to test full access. |
| Orthogonal rotations via learned constrained matrices | Can preserve information while adapting the basis; constraints or sequential factors add optimization/runtime choices. | Deferred; no assumption that a cheap short factorization covers all rotations. |
| **Retain x, add 256 learned linear features, apply a fixed orthogonal mix, reshape to 16×64** | Injective for every learned feature matrix. Dense global views avoid assigning semantic meaning to individual axes. Tensorization still imposes a basis-dependent prior. | **Chosen bank**, shared with all controls. |

[FT-Transformer](https://proceedings.neurips.cc/paper_files/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf) provides the per-object feature-token interface. [Numerical-feature embedding research](https://arxiv.org/pdf/2203.05556) supplies the main alternative explanation: input representations can improve MLPs as well as transformers. [MLP-Mixer](https://proceedings.neurips.cc/paper/2021/file/cba0a4ee5ccd02fda0fe3f9a3e7b89fe-Paper.pdf) and [gMLP](https://papers.neurips.cc/paper_files/paper/2021/file/4cc05b35c2f937c5bd9e7d41d3686fff-Paper.pdf) motivate strong shared-feature controls. These are method transfers, not imported geometry results.

## 3. Explicit forward computation and state

Input x is exactly the versioned canonical 768D vector. For MONET this is already after its inherited 1536→768 PCA; the proposal does not claim to preserve information discarded upstream. Raw and canonical APIs remain separate and apply inherited preprocessing exactly once.

Let learned `A:[768,256]`, learned offsets `E:[16,64]`, and frozen orthogonal `Q:[1024,1024]` define

```text
T0 = reshape([x, xA] Q, [16,64]) + E     # injective raw bank
Z  = four_residual_mixer_blocks(T0)       # [16,64]
p  = affine1024→32(flatten(Z))            # coarse code
y  = affine128→3(SiLU(affine32→128(p)))   # global 3D overview
```

Q is one frozen sign vector, normalized Walsh–Hadamard transform and frozen output permutation. It is stored implicitly, with 2,176 bytes of signs/permutation using packed signs and uint16 indices. A initializes to zero; E uses Normal(0,0.02). The bank satisfies

`||T0(x)−T0(x')||_F² = ||x−x'||² + ||(x−x')A||²`.

It has Jacobian rank 768 and an explicit inverse on its image, for every A. This is an input-information guarantee in real arithmetic, not a useful-neighborhood guarantee. Preserve **unnormalized T0** for local readout. LayerNorm, learned projections, softmax and final 3D compression may still lose distinctions.

**Root A: full-view attention.** Four pre-LN SABs, each two heads of width 32, Q/K/V/O affines64→64, FFN64→128→64 with SiLU, and two affine width64 LayerNorms. Queries and keys both depend on the source views before p exists. There is no initial fixed-query pooling stage.

**Root G: mandatory gated-MLP control.** Each block normalizes the full 16×64 input, applies affine64→336 and SiLU, splits into U,V of shape16×168, applies width168 LayerNorm to V, then uses `U * (S*LN(V)+b)` with S16×16 and token bias b16 before affine168→64 and the full input residual. It has input-dependent multiplicative interactions despite its static S. Per block it has **33,392 parameters and 1,118,208 leading matrix FLOPs**, versus A's **33,472 and 1,114,112**. This avoids both an irreversible input bottleneck and a large parameter/compute mismatch.

Both have the same four-block depth and identical initial A/E/code/root tensors. Corresponding front ends train separately thereafter; the comparison includes induced feature adaptation. For a stable common starting function, initialize A's attention output and FFN output matrices to zero; initialize G's output matrix to zero, its spatial weights Normal(0,0.001), and its gate bias to one. The residual stacks then initially return T0. Other affines use the shared named-module Xavier policy, biases zero, LN scale/bias one/zero. Hash both the common tensors and model-specific initialization. Equal initial predictions do not imply equal tangent features, gradient scales or optimization geometry. Zero outer matrices suppress gradients to their branch interiors on the first step, while their own gradients can be nonzero; admission includes a tiny synthetic implementation check that outer gradients appear and internal gradients can appear after the outer weights move.

A defined but **unfunded** joint-MLP alternative J replaces each block with a full residual `1024→16→1024` update on flattened normalized tokens. Root J has 370,787 parameters and far lower arithmetic. It is a serious efficiency alternative, not a fourth compulsory model or a claim that this narrow update is the best MLP.

## 4. A local head that does not have to pass through p

For chart j, let e_j be a 16D embedding and q=affine48→64([p,e_j]). Keep `T0` and Z available. With learned offsets L16×128, define

`B_delta = delta*[T0,Z] + repeat_rows(tile4(p)) + L`.

The cross-head uses LN(q) for queries, LN(B) for keys, **raw B for values**, two heads of width32, a query residual, FFN64→128→64 with SiLU, and affine64→3. The ordinary full head has delta=1. A matched bottleneck head uses delta=0 and thus only p and chart identity. Both have **47,555 parameters** and identical initialization policy. The full tuple (p,B) retains T0; raw values avoid one normalization-induced loss. The learned head can nevertheless ignore or collapse those features.

The fixed-ID Jacobian of a p-only head factors through `J_p,x`. The full head has additional T0/Z paths and can respond to directions in its nullspace. In a constructive example, sixteen registered 3D reads have joint Jacobian rank48, impossible if all factor through one 32D code. That construction uses fixed gates and is also available to the gated control below: **the registered-interface access distinction is not an attention separation**. At a point with a fixed pair of eligible charts, the actually served local output has only six components and rank at most six. Thus the rank48 witness is **not a lower bound obstructing the deployed top-two interface through 32D**. It neither establishes a globally sufficient p across routing cells nor proves that the fitted p loses useful directions.

**Mandatory full-value gated decoder H_g.** Replace the formerly funded 2096→22→3 head with:

```text
v = flatten([T0,Z])                       # [2048], raw values
r = SiLU(affine48→19([p,e_j]))             # [19], gate features
g = 1 + affine19→2048(r)                   # [2048], no sign/range constraint
y_j = affine2048→3(g * v) + affine32→3(p)  # [3]
```

The value path remains 2048D until **after** chart-dependent gating. The gate reads p and chart identity; attention's keys additionally read full features. This is a concrete alternative conditional computation, not a claim that the two classes are identical or that the gate dominates every MLP. It has **48,393 parameters**, 838 (1.762%) above the attention head, and **92,128 matrix FLOPs plus 2,048 products per chart**.

The removed joint MLP is retained only as an **unfunded** alternative. Writing its first affine as `W_v[vec(T0),vec(Z),p]+W_e e_j+b` shows that all registered outputs factor through one shared source-dependent **22D** vector. Supplying full input fields did not eliminate that bottleneck. Its 46,459 parameters/92,356 FLOPs cannot serve as the primary decoder attribution control here.

**Head initialization.** Use one chart-embedding tensor `e:[16,16] ~ Normal(0,0.02)`, copied byte-for-byte into all three heads. Full and p-only attention heads copy all corresponding initial tensors, including `L:[16,128] ~ Normal(0,0.02)`; all their affines use named-module Xavier-uniform weights/zero biases and LN one/zero. Their differing feature inputs mean their initial functions need not coincide. H_g initializes its 19→2048 gate-output weight and bias to zero, so g=1; its 48→19, 2048→3 and 32→3 affine weights use named-module Xavier-uniform and zero biases. Its initial function need not match attention. This declares the initialization difference rather than hiding it. Bind every tensor, component seed tag, decay mask and byte hash before the pilot; chart embeddings/L are not weight-decayed, affine matrices are.

**Why the replacement addresses this confound.** Let sixteen chart embeddings be the sixteen coordinate vectors and let the first sixteen of nineteen gate-hidden units produce independent `SiLU(k e_j)` codes. The gate affine can choose each chart's own three raw value coordinates; the common value output reads those positions. Sixteen registered outputs then have rank48 in an appropriate 48D value subspace without passing through one shared 19D or 22D **value** code. This proves an available construction, not the rank of the fitted bank/head or a top-two production obstruction.

The single conditional follow-up fits **exactly three heads on one frozen selected root**: **H_f full attention, H_p p-only attention, H_g full-value gated control**. It answers the specified access and decoder questions without another encoder or a fourth head. It does not estimate an architecture-by-access interaction, compare A/G chart representations, or isolate chart conditioning; those questions remain outside the roster.

## 5. Deployment and navigation contract

The model has fixed pointwise F and named-view A interfaces. Attention axes are `[record, head, feature_query, feature_key]`; the record axis is never attended. Parameters, Q, preprocessing, routing, frames and membership policy freeze per release. No corpus source-vector store, source-neighbor lookup or arrival optimization determines a coordinate.

Use one independent router for every local head: 16 Euclidean centroids fitted on a deterministic 65,536-ID subset of the declared A1M training role, in canonical source space, fixed k-means++ seed and at most 20 Lloyd iterations. Membership is nearest two, default chart nearest one, ties by immutable chart ID. Empty centers keep their previous value. These are trained centroids, not retained source support records. The same eligibility produces the same C for all head contrasts. Learned p routing is **not** tested by this card.

The supported product capability is **point-selected named views**:

```text
root(x, release) -> y
memberships(x, release) -> two ordered IDs, distance margins, flags
place(x, j, release) -> canonical local coordinate if eligible; else ineligible
select_region(rectangle, release) -> unsupported
switch(record, from_j, to_j, release)
    -> canonical destination if eligible, overlap status, visibility policy
```

A point selects its nearest chart without source-neighbor truth. The overview remains the fallback. Switching recenters on the selected record's canonical destination; only IDs shared between views have correspondences. Remove departing-only records and add arriving-only records at the switch, or fade visibility without claiming an interpolated global coordinate map. No same-point nonlinear correspondence is presented as a camera transform. Coordinates in distinct charts are not globally comparable distances.

The registry contains IDs, eligibility rules, frame transforms and training/alignment-fit overview bounding boxes as descriptive footprints. Fit one positive-scale similarity transform per chart to the root using only declared training/alignment-fit correspondences; freeze it after fitting. Raw local coordinates remain authoritative. A degenerate alignment retains the canonical local frame and an explicit missing-alignment flag, rather than inventing a transition. Similarity frames do not change within-chart distance ranks. The registry does not promise connected or selective footprints. A bounded audit on exposed panels reports footprint contamination/outside mass, source-neighbor and overview-neighbor boundary fractions, empty/overloaded selections, overlap availability, endpoint movement and appearing/disappearing membership. Arbitrary-viewport selection and continuous spatial zoom remain unsupported; this declares the capability boundary under the [navigation contract](../../navigation-contract.md). Sixteen charts also leave useful resolution at 100M unresolved.

## 6. Training, comparisons and falsifiers

Use existing A1M support/graph and exposed calibration/development roles. Inherited encoder/PCA exposure and identity unions are disclosed separately. This is a fresh common recipe, not a pure architecture change to an incumbent with adaptive rank negatives. Bind the exact manifests and software/build before any pilot.

The event and optimizer contract is the frozen [round-1 revision §4](round1-revised.md), SHA256 `359fef6d6dce9e24cd82441e47a2a3e5d99aa0fd21dfe26c9f879460f44724d9`, plus [closure clarifications](round1-clarification.md), with only the explicit architecture/initialization changes above. In brief: 16,384 events/update, 1,638 weighted-sampled positive edges labeled1 and 14,746 uniform nonself negatives labeled0; same counter-indexed successful event stream; FP32/no AMP/no TF32; fixed radial `q=clamp(1/(1+s),1e-7,1−1e-7)`; root mean BCE3+0.25*BCE32; AdamW1e-3, betas(.9,.999), epsilon1e-8, selective decay1e-4; gradient clip1; LN epsilon1e-5 and attention temperature sqrt32. Warmup4096 then cosine to1e-5 at650,874 committed updates, with no prefix restart. No dropout or batch statistics. Use a separate round2 seed namespace, 2026103021–2026103025 for initialization, root events, chart events, router/Q, and ID selection respectively, with component tags.

Failed numerical steps restore the last committed model/optimizer state and retry the **same** event batch once under the same recipe. A second failure aborts the pair. Pair evidence uses the last common **retained, qualified** checkpoint, not an unsaved step. Hash requested chart IDs, endpoint IDs, labels and effective weights; include event generation/hashing and transaction costs in the pilot. Slice sizes are chosen from the registered cost-only ladder before fresh fits and then fixed. An identity/replay failure blocks that path's admission.

For local training, freeze the selected encoder. All heads use the same common-router eligible original positive edges, sampled by original weight then assigned uniformly among shared charts; do not multiply edge mass through duplication. Draw negative chart IDs from that induced positive-chart mass, then two nonself members. Use the same event counts and replay policy, kernel and optimizer. Head schedule: 1,024 warmup updates, cosine to1e-5 at65,536. No p loss is applied while the encoder is frozen. Require at least 1,024 distinct eligible positive endpoints per chart before fitting and positive supervision of at least 80% of that chart's training members by the common retained endpoint. These counts depend on the common eligible graph/event stream, not head quality. Failed thresholds remain support-limited cells under the explicit scoring policy below.

**Primary root discriminator:** A versus G on OpenAlex, same source IDs, shared initial function, support, objective and committed events. Root utility uses the registered six full-reference budgets, exact tie mass, zero/inverse tails, false-neighbor severity, collisions and supported cohorts. At the primary163,840 checkpoint require B15 gain≥0.5pp with paired interval excluding zero, while each broad/relative budget excludes harm worse than−1pp, zero-B15 excludes harm worse than+1pp, and supported cohorts exclude B15 harm worse than−2pp. Also report81,920; a favorable first checkpoint alone is not a pass.

The code mechanism is a scale-invariant rank-overlap composite at K64/256/1024 on fixed4,096 queries and16,384 separate references: ≥1pp with interval excluding zero. For each query, source/map fractional cutoff memberships s_i,m_i each sum to K; use `Q_K=sum_i s_i*m_i/K` and `R_K=(Q_K−K/M)/(1−K/M)` for that query's M eligible references, then average queries and the three K values. Complete boundary ties use independent fractional inclusion, with full tie sizes retained. Fixed-event loss and training-only scalar calibration are diagnostics; a pure loss win does not establish geometry. A 3D gain without a code gain can still be useful with a different explanation. Require ≥90% distinct training support receiving positive supervision and≥80% within every sufficiently populated frozen training cohort; otherwise mark support adequacy unresolved. Report distinct edges/endpoints, repeated event mass, effective work and uncertainty separately.

**One conditional local discriminator, bound to the served default.** The primary query panel is the same declared OpenAlex exposed unseen panel of 4,096 query records, against the same clean one-million-reference role used for the root comparison. Exact IDs, exclusions, full-reference source-top-15 weights, family IDs and base query weights are frozen and hashed before fitting. Fitted-query and additional rare-cohort panels remain separate.

For query q, choose **once**, independently of outcomes and budget,

`j*(q)=argmin_j (||x_q−c_j||², immutable_chart_id_j)`.

Let `m(r)` be a reference's frozen ordered nearest-two chart IDs and

`V(q)={r in full_reference_role: j*(q) in m(r)}`,

with the inherited identity/self exclusions. Use this **same j*, V(q), full-source truth and query weight** for H_f, H_p, H_g and unchanged root coordinates. Root/same-window ranks Euclidean distances between the original root coordinates of q and the references in V(q); each head ranks its own fixed j* coordinates for those exact IDs. No source reranking, candidate union, better-view oracle, or score-dependent chart selection enters the primary.

The six integer budgets are `15,250,2000,ceil(.0001*N),ceil(.001*N),ceil(.01*N)`, where N is the eligible **full-reference** population before chart filtering. Apply the same budget to every method and record its clipping to |V(q)|. Preserve complete independent fractional source/map boundary ties. With full-reference source membership weights s_qr summing to one, define `C_q=sum_(r in V) s_qr` and `R_h,q,B=sum_(r in V) s_qr * map_inclusion_h,q,r,B`. A valid empty window gives C=R=0; it is not silently omitted. Report C,R,1−C,C−R and conditional R/C only where C>0. C must reproduce exactly across heads.

**Query weighting and uncertainty.** The primary is the natural record-weighted mean `R_h,B=sum_q a_q R_h,q,B`, with one contribution per query, not one per eligible chart. For the ordinary self-weighted panel, a_q=1/4096. If the existing role manifest records unequal inclusion probabilities pi_q, the binding rule is `a_q=(1/pi_q)/sum_(q') (1/pi_q')`; freeze the resulting vector from that design before the pilot, and block admission if the necessary design weights are unavailable. Extra rare-region strata do not enter this mean. Use the same a_q for all methods, C, tails and differences; report chart-balanced means only as secondary. Paired family resampling draws the registered query families with replacement, retains all member queries and their base weights, and renormalizes within each replicate. Use 2,000 shared replicates, tagged seed 2026103025/local-default-family-bootstrap, and percentile 95% intervals. These are fixed-fit exploratory intervals, not simultaneous confirmatory or seed-robustness claims.

**Failed-chart policy.** Keep every planned primary query in the denominator. A missing/nonfinite/unqualified head artifact, failed exact serving check, no eligible positive edges, or failed common chart-support threshold makes every affected query/chart cell explicitly invalid or support-limited. Do not replace its j* with the second eligible chart, drop its queries, impute a favorable score, or substitute overview fallback into the primary geometry contrast. Report the affected total base weight and family/cohort mass; the complete primary aggregate is **unscorable/incomplete**, and no complete primary pass is awarded while any positive-weight primary cell is invalid. A valid but empty reference window remains a scored zero, as above. Operational overview fallback is still allowed by the API but is a separately labeled pipeline result.

A descriptive supported-only panel may use only charts meeting the common eligible-endpoint and planned-event exposure rules, with that subset fixed before inspecting any head quality. Its query mass and exclusions are disclosed. Numerical failure cannot be used to redefine that subset; any failed model cell remains unscorable there. This panel cannot replace the full primary population or satisfy its gate.

**Local contrasts and interpretation.** Predeclare H_f−root/same-window, H_p−root/same-window, H_g−root/same-window, H_f−H_p and H_f−H_g. A useful full-attention local result first requires H_f−root/same-window B15≥0.5pp with paired interval excluding zero and the registered broad/relative/zero/cohort harm limits. H_f−H_p at that same margin supports the statement **“access to these additional computed features helps this decoder on this frozen parent.”** It does not prove p lost information. An attention-decoder advantage additionally requires the same useful margin and harm bounds over H_g. If H_g matches or dominates attention, prefer the better measured cost/utility point and do not credit attention decoding. H_g can separately earn local utility over root without validating attention. Report full-reference root/all context, actual mean/p95/p99/max payload, boundary/interior cohorts, caches, seams and navigation movement. A local win over root/same-window establishes new geometry beyond filtering; chart conditioning itself remains unisolated.

The second eligible view, candidate union, chart-balanced average and oracle-best view, if reported, are explicitly secondary and cannot satisfy a primary gate. A union pays its combined payload and uses a separately defined ranking rule; this card does not add such a scorer or fit.

Select the frozen parent prospectively: at the final common cost-admitted root endpoint, apply the same utility/harm rule and use A only if it passes the A/G utility gate; otherwise use G if valid and not dominated across the registered profile. This does not replace the initial screen's primary163,840 report; retain the full registered curve. If neither is valid or both show unacceptable root/collision behavior, no automatic local card. This selection is exposed-development selection and does not establish confirmation. All local-head comparisons condition on the same selected fit.

## 7. Resident state, active work and deployment cost

| Root | Trainable parameters | FP32 weights | Leading structured arithmetic/point |
|---|---:|---:|---:|
| A: four SABs | 368,931 | 1,475,724 bytes | 4,936,448 |
| G: four gated blocks | 368,611 | 1,474,444 bytes | 4,952,832 |
| J: four joint residual MLPs; not fitted in this card | 370,787 | 1,483,148 bytes | 742,144 |

These counts include the signed-Hadamard arithmetic but exclude normalization, activation, softmax and gate products. Equal leading arithmetic is not equal latency. Four small sequential blocks and a transform with multiple stages may be poorly served by actual kernels. [Detailed counts](round2-math.md) include the dense-folded export alternative, which adds storage and arithmetic but might execute faster. Algebraic equality after folding is not byte equality; qualify it as a separate release.

Each H_f/H_p attention head adds 190,220 parameter bytes and 584,064 leading FLOPs for the first chart; a second chart sharing K,V adds 59,776. H_g adds **193,572 parameter bytes** and **92,128 matrix FLOPs plus 2,048 products/chart**. Sharing its p-only output skip saves 192 matrix FLOPs on a second chart; no other saving is assumed. The three-head research roster totals **143,503 trainable parameters / 574,012 FP32 weight bytes**, 1,934 parameters more than the old roster. Only the selected deployed head is needed at inference. These exclude optimizer, gradients and runtime buffers. Source centroids add49,152 bytes, norms64 bytes, and24,576 leading route dot-product FLOPs/point. Frame/registry state and the2,176-byte Q descriptor are additional. MONET's inherited PCA would add4.5MiB plus means/state if transfer were later admitted.

T0 alone occupies4KiB/endpoint,128MiB at32,768 endpoint occurrences. One G block's expanded activations alone occupy672MiB at that full update size. Retained `[T0,Z]` would cost8.192GB per million records; **the card does not cache it corpus-wide**. Use frozen encoder recomputation during head fitting and charge it. Store root plus two chart coordinates and membership IDs/stable IDs at46bytes/record before index/container overhead, or explicitly charge source-input availability and recomputation if only root coordinates are cached. Full reference search/loading/rendering is separate from neural placement.

Measure actual GPU peak allocated/reserved memory, host loader RSS, unique endpoints, event throughput, failed work, CPU clustering/scoring, scratch and retained bytes. Complete serving timings start at the declared raw encoder output and include preprocessing, root, route and requested chart, with cold/warm singleton and B32/256/1024. Qualify exact singleton/reorder/mixed-batch/reload outputs for root, code, memberships, eligible charts and frames on the **timed path**. A canonical per-record fallback may be required; do not time an unqualified faster path or relax exact persistence to tolerance.

## 8. Costed card, limits and choice against round 1

**Ceiling: six GPU-stage hours total, not an added allocation.** CPU forecast≤40core-hours and newly retained artifacts≤1GiB; scratch/free-space floors require fresh admission. No corpus-wide latent cache, full-density sweep, MONET transfer, seed sweep or promotion is included. The definitive resource ledger counts failed attempts and all pilots.

**Initial two-hour card:** OpenAlex A/G, checkpoints81,920/163,840. Reserve0.15h hard-stop pilot/qualification,1.20h root fits,.35h projection/profiles,.30h overhead/failure allowance. Use the exact complete training path in the pilot: bounded slice probes,512 warmup and4,096 timed updates if the hard cap permits, event hashing, loader, snapshots/checks and FP32 arithmetic. Forecast `sum(updates/rate_arm)` with a1.20 time multiplier and memory below80% of timestamped available memory. The two163,840 prefixes require a simplified common rate75.85updates/s within1.20h before this allowance. If unavailable, bind both to81,920 from cost information before quality; if that is infeasible, the card is resource-limited. No optional third root is added.

**Single conditional four-hour card:** reserve2.20h for matched OpenAlex encoder continuation,1.00h for the three local heads on the selected frozen encoder,.50h for projection/profiles,.30h for qualification/failures. From two163,840 prefixes, completing both650,874 roots requires974,068updates, or122.99updates/s in2.20h before allowance. If that fails measured admission, choose the predeclared common327,680 root endpoint instead (327,680remaining updates;41.37/s). Recompute from actual prefixes: two81,920 prefixes require1,137,908 or491,520remaining updates, respectively. The selection between horizons uses cost information, not a favorable intermediate score.

Three 65,536-update local heads still require 196,608 updates, or 54.61 updates/s in the 1.00h fit slot before allowance (65.54/s after the 1.20 multiplier under the simplified equal-rate assumption). A common 32,768 endpoint requires 98,304 updates, 27.31/s before or 32.77/s after allowance. **Remeasure the complete local path after substituting H_g:** admit using `1.20*sum_h(U_h/measured_rate_h)` plus charged construction, projection, qualification and scoring, including encoder recomputation. The gated head receives no artificial arithmetic padding. Equal events and actual time are both reported. If the complete three-head contrast cannot fit, bind the common 32,768 endpoint from cost information before any head outcome, or leave local testing unrun. Keep all three heads, all default-view failure cells, and the original six-hour ceiling. Local pilot/qualification/construction work uses the already reserved conditional-card slots; no extra fit or allowance is created.

Round2 is the preferred exploratory replacement because it tests interactions while all canonical information is still available and provides a route for detail to bypass the overview code. Round1 is cheaper to implement and already design-closed, but cannot answer this new access question. Do not spend both six-hour cards without a coordinator reallocation inside48hours. If Round2's transform/four-block implementation fails cost admission, retain its mathematical result and use the already-closed Round1 pair as the alternative candidate; that is not an empirical negative for either family.

## 9. Strongest objection and outcome interpretation

The architecture may be an elaborate way to keep x available. Its benefit could come from the injective skip, learned linear features, fixed token basis, four residual blocks, source-pair objective or local contract. A full-information gated/ordinary MLP may learn the same geometry more cheaply. The selected Q is not a semantic decomposition or a rotation-invariance guarantee. A learned32 code may already suffice on the relevant manifold, making bypass access redundant. Attention can collapse even an injective bank, and a source-coherent chart can be disconnected in the overview.

The [tiny reference sketch](round2_checks.py) and [receipt](round2-checks.json) ran in one nice-19 process with empty CUDA visibility, all thread variables one, a512MiB address-space cap and10-second CPU cap. It completed immediately at about12MiB RSS. Python binary64 checks give input reconstruction error2.23e−16, distance-identity error1.78e−15, Jacobian-Gram error4.45e−16 and attention finite-difference error5.32e−11. It also verifies parameter/arithmetic counts and unit-source rotation, pooling-collapse and chart-access witnesses. These are small algebra examples, not trained performance or FP32 production qualification.

If A beats G at equal event work and acceptable measured cost, the evidence concerns this normalized cross-view mixer versus this multiplicative mixer. If G matches, prefer its actual cost; attention has not earned an advantage. If H_f beats H_p, additional computed-feature access helped that decoder on the selected frozen root; if H_g matches attention, credit access/features rather than attention decoding. If only code or surrogate metrics improve, the displayed-map objective remains unresolved. Fixed-fit query intervals do not establish seed, basis, support-draw or full-population robustness. No result in this bounded development card establishes universal basemap quality.


## 10. Revision-specific mathematics and remaining limits

The original bank argument remains correct: `J_T^T J_T=I+AA^T`. Since A has at most rank256 in ambient dimension768, its minimum singular value is actually **exactly one** in real arithmetic. That strengthens the bank statement only; the learned code, downstream attention, FP32 implementation and displayed geometry retain all previous qualifications.

The rejected shared22 control factors as `h_j(x)=W2 SiLU(z(x)+We e_j+b1)+b2`, with `z(x)=Wv[vec(T0),vec(Z),p] in R22`. Its sixteen-output Jacobian rank is at most22. H_g instead has
`y_j=Wout diag(g_j(p)) v + Wskip p + b`, and its differential includes
`Wout diag(g_j) J_v + Wout diag(v) J_gj,p J_p + Wskip J_p`.
A direction in ker(J_p) can survive through the first term. The gate's 19D controller is therefore not a shared19 value bottleneck. Its gate also lacks attention's full-feature key dependence; that is a remaining declared mechanism difference.

Count H_g as chart embeddings256 + gate controller931 + gate output40,960 + value output6,147 + p skip99 = **48,393**. Leading matrix arithmetic is `2*(48*19+19*2048+2048*3+32*3)=92,128`; gate multiplication adds2,048. No chart L tensor, softmax or attention norms are hidden in this count.

**Feature access need not mean information loss.** For a one-dimensional source manifold `x(t)=(t,t²)`, p=t is injective. At query t=1, references t=0 and2 have source squared distances2 and10. Any scalar affine readout of p ties the two map distances, whereas the available t² feature orders them correctly. A full-feature gain can therefore arise from easier approximation or optimization even when p is sufficient in principle. This construction concerns a restricted decoder, not an impossibility theorem for H_p. The registered full/p-only contrast estimates practical feature-access benefit for these trained heads.

The revision's [tiny checks](round2-revision-checks.py) and [receipt](round2-revision-checks.json) verify the replaced control's shared-code failure, an available gated rank48 construction, counts, default-versus-second/union selection, invalid-cell handling and zero-outer gradient opening. They use only synthetic scalars/small arrays. Production FP32 inference, default-view scoring, complete-path cost admission and trained quality remain unverified. There is no added training arm, source population, fit sweep or budget entitlement.

