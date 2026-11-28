# M3 round 4 — defer a multigrid network; retain a stronger flat baseline

**Research decision, October30,2026: no new GPU fit card is requested.** A bounded coarse correction on the64-slot source memory can be made mathematically valid, but the current operator lacks a conditioning problem that warrants it. A cheaper flat step improves the uniform contraction bound, and a source-valid construction makes the safeguarded coarse correction nearly inert. Preserve the candidate below for a later question; spend the first M3 allocation on the existing revised R2 comparison, subject to its complete-cost admission. R3 remains the source-alignment alternative. No frozen prior recipe is changed.

This is the requested fourth-round investigation, not a trained result. Only a tiny standard-library scalar construction ran. No corpus, checkpoint, accelerator, source graph, active queue or protected outcome was accessed. The [mathematics](round4-math.md), [primary sources](round4-sources.md), [code](round4_cpu_check.py) and [receipt](round4_cpu_check.json) distinguish mathematical validity, numerical illustration and unqualified deployment.

## What is new

R1 asked whether graph-derived spectral fields help as auxiliary supervision. R2 made a genuine query-conditioned nonlinear operator over learned internal memory. R3 attached queries to frozen source anchors, then used a relation-only permutation factorial against same-memory attention. R4 asks whether replacing several flat fine steps by **one bounded coarse Newton correction** offers a defensible advantage.

The proposed difference is inside each point's64-dimensional probability state. It neither places arriving records jointly nor optimizes final coordinates. It does not add graph data or chart-local capacity. Fixed source memory is permissible model state; its producer and information exposure still count. The frozen06:45 evidence separates native insertion-anchor density from fitted geometry, reinforcing the need to hold the anchors fixed. It supplies no evidence for this internal hierarchy. [Context update](../../evidence/context-update-0645.md)

The relevant literature separates three ideas. Multigrid can parameterize **linear blocks**, as in [MgNO](https://proceedings.iclr.cc/paper_files/paper/2024/hash/eb3c8135137c8a60425a0320869ad87e-Abstract-Conference.html). Coarse corrections require a suitable space/solver relationship, as framed by [Xu's subspace-correction theory](https://epubs.siam.org/doi/10.1137/1034116). Constraint preservation needs its own construction, as illustrated by [FASCD](https://arxiv.org/pdf/2308.06888). None establishes a useful64-anchor basemap or licenses unconstrained learned transfer operators. Checked primary sections and limits are recorded in the source ledger.

## Concrete candidate C: two fine steps, one coarse correction, two fine steps

Retain R3's canonical source preprocessing,8192-row training-only candidate panel,64 farthest-first anchors U64×768, conservative FP32 affinity A64×64, source attachment p64, full-input trunk h1024, query q16, source keys/values K/V64×16 and final `[h,q,z^T V]`→128→3 decoder. R3's detailed source producer is preserved; this analysis produces no actual corpus U or A.

Build8 frozen coarse groups of exactly8 anchors from U. Use8 source farthest-first seeds, then deterministic nearest-seed assignment with capacity8 and immutable-ID tie breaking, with seeds reserved to their own groups. This can force unrelated anchors together; the failure below uses that fact. Store labels64 and seed IDs8. P has one nonzero1/sqrt(8) per row; restriction is P^T. These groups are internal and are not additional served views.

To make the same coarse information explicit to a flat competitor, every candidate receives chi_ij=[same group]. Use the common gate

`g_ij=A_ij[.1+.9 sigmoid(2a_i a_j+theta chi_ij)]`,

with one trainable theta initialized0. Gates remain fixed during a point's finite solve and their maximum weighted degree remains≤1. This is one extra shared parameter beyond R3. There is no new loss or teacher. A future fit would differentiate the actual finite path; no equilibrium derivative is implied.

The internal energy is R3's fidelity-plus-robust-difference energy, with delta1/64. The exact forward is:

```
p = source_softmax(x); q,h = full_input_network(x)
g = conditional_gates(x, U, A, coarse_labels)
z = p
repeat twice: z = z - 0.5 * grad_E(z; p,g)
G, E0, C = fused_gradient_energy_and_Pt_H_P(z; p,g,P)
r = P.T @ G
if r is nonzero:
    e = cholesky_solve(C,r)          # 8 x 8, one factorization
    d = -P @ e                     # mass zero
    D = dot(r,e); require D > 0
    alpha = min(1, 0.99*min(z[i]/(-d[i]) for d[i]<0))
    trial = z + alpha*d
    if E(trial) > E0 - 0.25*alpha*D:
        alpha = alpha/2; trial = z + alpha*d
        require E(trial) <= E0 - 0.25*alpha*D
    z = trial
repeat twice: z = z - 0.5 * grad_E(z; p,g)
y = decoder(h,q,z.T @ V)
```

The two-trial bound is proved in the math note. A valid zero direction skips the correction. Every branch is per point; another arriving record does not alter it. A numerical qualification failure is reported, not repaired by hidden clipping or extra iterations. Fixed finite branching supports the reusable function contract, but production order/reload/batching parity and derivatives remain unqualified.

Serving retains R3's API: one canonical y(x), top-two z memberships with immutable-anchor-ID ties, default top-one selected view, and placement only if the requested named view is eligible. Every view filters the same coordinates. No rectangle selector, arrival-batch graph, view union, local layout or continuous navigation claim is added. Reference payload and index contents depend on the declared population revision even though old coordinates/memberships do not.

## Stronger controls and what the mathematics settles

The **flat control F7** has the same U,A,P/chi,p,h,q,K,V,g, decoder and learned theta, and takes seven ordinary steps of size1/2. Its coarse labels reach the network through the same gate term; there is no extra corpus information in C. Seven fine edge passes match C's maximum of four fine, one fused gradient/Hessian/current-energy, and two trial-energy passes. They do not match wall time: C also assembles/factors/solves an8×8 system and computes a positivity cap. F6/F4 in the scalar receipt explain the example only; they are not additional proposed trained arms.

A serious **attention alternative A2** is the frozen R3 two-block width16/two-head memory attention, given the same hierarchy-aware g and an additional per-layer/head scalar gamma multiplying chi in each logit. Four gamma parameters initialize0. It retains p,q,K/V and the full-input bypass, so it can use, ignore or invert the hierarchy relation. At release all three alternatives have the same source anchors and source-derived hierarchy. C/F7 have3,719,956 parameters; this A2 has3,726,573. Common parameter initialization can be matched in any future registration; it would not match initial functions or optimization paths. No fit recipe or three-arm GPU card is admitted by this document.

The key new derivation is **eta=1/2**, not another level. Maximum gate degree≤1 gives I≤H≤3I and a simplex-preserving flat contraction factor1/2. Six half-steps have error factor≤1/64; R3's frozen six one-third steps have≤(2/3)^6. This comparison is about the same fixed internal energy, not learned source recall. R3 remains unchanged, because changing its finite computation would change the submitted scientific recipe.

The coarse correction is a descent direction because C=P^T H P is SPD. It preserves total probability because P contains the constant vector. Its positivity cap plus at most one halving preserves feasibility and ensures energy descent in real arithmetic. Those properties do not prove rapid convergence, a better finite representation, or useful geometry. A direction orthogonal to the coarse space is untouched; a tiny feasible alpha makes even a strong projected residual ineffective. Independently learned restriction/prolongation can turn an exact coarse solve into an ascent step.

A fixed linear hierarchy with fixed smoothers and coarse solve is a linear map z=Cp, so its readout compiles into V'=C^T V. The useful remaining computation here is precisely what varies with x/z: nonlinear robust flux, conditional g, Hessian, coarse factorization and constrained step choice. Outer nonlinear activations in MgNO do not disappear merely because each inner linear block can be represented by one matrix. At64 slots, the finite-memory folding observation is especially relevant.

## A concrete reason to defer

The synthetic memory contains one isolated unit anchor and63 nearby distinct unit anchors. Balanced capacity puts seven cluster members in the isolated anchor's coarse group. The legal source query gives that isolated slot probability≈6.6×10^−17. After two fine steps, a full Galerkin correction lowers E but drives that slot to≈−1.62×10^−4. Preserving positivity limits alpha to≈4.51×10^−6.

| Scalar internal result | L2 error to a100-step reference |
|---|---:|
| Four flat half-steps |0.000499225|
| Two fine + guarded coarse + two fine |0.000499224|
| Six flat half-steps |0.000121983|
| Seven flat half-steps |0.000060293|

This is a falsifying construction for the claim that a source-derived balanced hierarchy and valid energy descent necessarily accelerate the private solve. It is not evidence that this corpus commonly has the same hierarchy pathology. The reference is an analytical near-equilibrium illustration, not a useful map target. More accurate minimization can still harm source order or erase transients that the end-to-end decoder uses.

## Work and storage, including the coarse setup

No producer is free. A standalone future corpus instantiation would inherit the full R3 panel/U/A producer:25,165,824-byte FP32 panel plus50,331,648-byte FP64 work copy; at most805,306,368 source dot-product FLOPs for anchor selection and3,096,576 for its pair distances. The hierarchy reuses that64×64 distance table; it adds at most8×64 seed-distance updates and56×8 assignment comparisons, plus fixed ID ordering. No extra source rows are exposed. If a byte-identical U/A/distance artifact were reused, its original work remains in the cumulative ledger and its source exposure remains inherited. A/A-permutation factors from the R3 factorial are not silently reused as trained results.

U stores196,608 bytes, A16,384, K/V8,192 at release. Coarse labels require64 uint8 bytes and seed IDs64 bytes; optionally store chi as512 packed bytes (4096 bits) or derive equality from labels. A dense P is unnecessary. The producer's64×64 FP64 distance table is32,768 scratch bytes. Reconstructing that table after its disposal costs the stated source pair-distance work again. Source lookup at inference is64×768 dot work, not a search over the corpus.

The common affine/dot count is the corrected **7,484,160 FLOPs/point** from the preserved R3 revision. Shared training K/V production remains3,145,728 matrix FLOPs/update with backward; it caches only after release. The new gate term adds4,032 multiply/add operations/point. Trunk/head activations, source softmax, gates and quantized input path remain as in R3.

Let M=64, E=2016, E_cross=1792, j∈{1,2} be energy trials and n_-≤64 the number of negative direction entries. With multiplication/addition/subtraction counted separately from divisions, comparisons and nonlinear functions:

| Mixer work beyond the common path | Arithmetic/primitive scope |
|---|---|
| F7 | E+7(8E+3M)=116,256 scalar operations;14,112 reciprocal square roots. eta*g is computed once per point. |
| C: four fine steps | E+4(8E+3M)=67,296 operations;8,064 reciprocal square roots. |
| C: fused G/E0/C and restriction |12E+8E_cross+3M+1+2M=38,849 operations;2,016 square roots and2,016 reciprocals. |
| C: factor, solve, direction and D |204+128+64+16=412 operations;28 Cholesky divisions,8 square roots,16 solve divisions. |
| C: positivity and trials |n_- operations and n_- divisions, plus j×16,452 operations and at most one halving. Also64 sign tests, up to64 ratio/min comparisons and j energy comparisons. |
| C total upper envelope |139,526 scalar operations;8,064 reciprocal square roots;6,056 square roots including Cholesky;2,016 reciprocals; at most108 further divisions. This is a conservative operation upper bound, not a timing estimate. |
| Hierarchy-aware A2 |R3's1,312,768 additional matrix FLOPs and155,007 other scalar operations, plus32,768 chi-logit multiply/add operations. R3's attention nonlinear functions/normalizations/logs remain. |

The C count uses one fused pass for the current gradient, energy and coarse Hessian; the scalar code implements that fusion. A production implementation that splits it must charge extra passes. The illustrative Python uses ordinary sqrt/division to realize some reciprocal-square-root expressions; the table specifies algebraic primitives, not its interpreter instruction count or device kernels. Memory traffic, launch overhead, branching, deterministic reductions and all backward work are additional measured costs.

A scalar forward can reuse eight M-vectors, two8×8 matrices and four8-vectors plus E gates:10,752 FP32 bytes/point, excluding common source/trunk state. This is an explicit workspace schedule, not a training-peak guarantee. Backpropagation through solves, branch/min paths and fused derivatives needs a separately qualified saved-state/checkpoint design. The existing8GiB device cap has not been shown feasible. Attention's larger saved probability arrays also need the already specified checkpointing. Final reference decoding, IDs, postings, payload search, full-truth rank scoring and top15 severity/collision I/O remain the complete R3 serving obligations if a future corpus card is registered.

## Complete bounded analysis card; no GPU tranche

The selected action is **D0: algebra and a tiny source-valid counterexample**, not a new trained comparison. It is complete in this submission and reproducible from the linked standard-library script. Its future independent replay, if selected as shared analysis, has a cap of **zero GPU-stage hours, zero fits, one CPU-core minute,384MiB address-space limit,16MiB scratch and1MiB retained**. Each invocation also retains the original30s wall limit and one-thread/nice19 environment. Inputs are generated64-node synthetic vectors; there is no inherited checkpoint, corpus graph, teacher or query/reference scorer. Standalone and compatible-reuse cost are identical; no producer reuse is needed.

Three development invocations used about.039s,.040s and0.040s of timed Python wall work, with peak VmHWM below14MiB. Their combined shell work stayed below the one-minute ceiling. The final receipt freezes the fused implementation; the earlier unfrozen draft over-separated edge passes and is not a trained attempt. Research reading/writing and independent review time are not represented as GPU-stage work. All final files fit comfortably within1MiB. No meaningful speed claim is based on these interpreter timings.

The analysis answers its registered question by exposing a valid stronger flat step, a sufficient bounded coarse safeguard and a legal failure construction. A successful replay establishes those scalar inequalities only. Failure would reopen the mathematics/implementation; it would not select another hierarchy. There is no automatic three-arm fit, diagnostic continuation or reserved portion beyond the existing48-hour portfolio. A new trained primary question would require a fresh complete-cost card with C/F7/A2 or a narrower justified comparator, full scorer roster and unchanged source information. Lower E alone could not qualify it. Geometry noninferiority and measured end-to-end work would be necessary for a systems-improvement claim; a source-recall gain at higher work would instead be an architecture tradeoff.

## Decision across the four rounds

1. **First allocation:** revised R2 input-conditioned operator/attention/MLP screen, conditional on the root's measured complete cost and registered exposure floor. Its nominal timings remain estimates, not qualification.
2. **Conditional next question:** R3's complete source-alignment factorial if useful finite computation or source-grounded eligibility is the selected priority. Keep its four arms and frozen recipe; this analysis supplies no permission to swap in half-steps after seeing outcomes.
3. **Archived alternative:** R1's minimal auxiliary-supervision study if the priority is useful graph-field targets; deferred atlas remains separately unadmitted. It answers a different inference question.
4. **Defer R4 fits:** retain the proved half-step and constrained coarse mechanism. Revisit hierarchy only if a deliberately changed, registered operator has demonstrated difficult residual modes, a coarse-space approximation property or actual residual capture, and feasible positive correction steps. Larger memory alone is not enough while the fidelity/degree normalization keeps condition number≤3. Source-neighbor and complete-cost evidence must still decide utility.

This ordering could change if the coordinator prioritizes source windows over generic internal computation. The current analysis does not justify a hierarchy allocation merely to keep every architecture family active.

The learning record distinguishes four decisions. **Validity:** the declared scalar witness and arithmetic checks pass; production precision, gradients, training memory and source producer are unqualified. **Mechanism:** the half-step guarantee and safeguarded coarse descent hold under the stated assumptions; balanced source aggregation can nullify that correction. **Utility:** no corpus recall, payload, inverse tail, collision or navigation result was measured. **Promotion:** no hierarchy model is proposed for deployment or automatically selected fitting. The next discriminating question is whether a different explicitly registered energy/hierarchy has enough useful coarse residual and feasible step size to beat the stronger flat path at complete cost.
